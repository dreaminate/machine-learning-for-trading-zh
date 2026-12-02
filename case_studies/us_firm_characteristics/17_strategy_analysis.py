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
# <a id="us-firm-characteristics---strategy-analysis"></a>
#
# # 美国公司特征——策略分析
#
# 本笔记本将美国公司特征案例的回测注册表整理为本案例的策略评估。指标使用分块自助法置信区间报告；每项比较都通过 `backtest_paired_metrics` 进行；留出集结论采用配对比较，而非直接比较点估计的差值。跨案例比较留到第 20 章。
#
# **学习目标**
#
# - 从注册表读取带不确定性信息的回测指标（带置信区间的 Sharpe、PSR、DSR），而非抄录点估计。
# - 根据选中验证运行的完整策略规格确定唯一的留出集评估，而非根据留出集表现进行选择。
# - 根据入选股票的流动性特征构建贴近微盘股的扩展成本网格，量化实施摩擦。
# - 区分两种置信区间包含零的情形：效应不存在，或一年的留出窗口过短。
#
# **教材对应**：第 20 章 §20.1（本章 §9 的交接材料供第 20 章跨案例汇总使用）。
#
# **前置条件**：本案例流程已运行至 [`16_holdout_backtest`](16_holdout_backtest.ipynb)；注册表位于 `case_studies/us_firm_characteristics/run_log/registry.db`。
#
# **范围**：不训练，也不重新回测。本案例流程会在本笔记本运行前登记配对指标的派生行；此后本分析只读取注册表。

# %%
"""美国公司特征——策略分析。"""

import datetime as _dt
import json
import sqlite3

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# ml4t.diagnostic 会加载 cudart；必须先导入 torch，才能优先解析其捆绑运行时中的符号。此处仅为触发该副作用而导入，ruff 无法识别这一点；若没有 noqa，清理无用导入时会删除它，导致笔记本加载 cudart 失败。
import torch  # noqa: F401
import yaml
from matplotlib.colors import LinearSegmentedColormap

# %%
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.integration import (
    BacktestReportMetadata,
    generate_tearsheet_from_run_artifacts,
)
from ml4t.diagnostic.visualization.backtest.tail_risk import plot_tail_risk_analysis
from ml4t.diagnostic.visualization.portfolio.drawdown_plots import (
    plot_drawdown_underwater,
)
from ml4t.diagnostic.visualization.portfolio.returns_plots import (
    plot_annual_returns_bar,
    plot_cumulative_returns,
    plot_monthly_returns_heatmap,
    plot_returns_distribution,
)
from ml4t.diagnostic.visualization.portfolio.risk_plots import plot_rolling_sharpe

# %%
from case_studies.research.population import split_unpublished_members
from case_studies.research.workspace import open_study
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.benchmark import load_benchmark_metrics, load_benchmark_returns
from case_studies.utils.conformal import CALIBRATION_VERSION
from case_studies.utils.external_benchmarks import (
    align_to_strategy_monthly as align_external_benchmark_monthly,
)
from case_studies.utils.external_benchmarks import (
    compute_benchmark_diagnostics,
    compute_subperiod_diagnostics,
    load_ff_market_returns,
)

# %%
from case_studies.utils.factor_attribution import (
    compute_bootstrap_ci,
    compute_rolling_exposures,
    load_factor_data,
    plot_attribution_waterfall,
    plot_rolling_exposures,
    run_factor_regression,
    run_placebo_benchmark,
)
from case_studies.utils.notebook_contracts import degenerate_prediction_sql
from case_studies.utils.registry import (
    load_backtest_fold_metrics,
    load_backtest_metrics,
    load_paired_metrics,
    load_prediction_index,
)
from case_studies.utils.strategy_analysis import (
    ci_status,
    fmt_gate,
    gate1_validation_sharpe_geq_zero,
    gate2_holdout_diff_not_excludes_zero_negatively,
    rank_backtests_on_common_support,
    resolve_solvent_carrier,
    select_holdout_self_backtest,
)
from utils.paths import display_path, get_case_study_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, add_message_title, ml4t_diverging, show_with_alt

# %% [markdown]
# Papermill 只会覆盖下方单元格中的名称，不会覆盖其他位置。若没有该单元格，笔记本就无法通过生产环境使用的同一运行器按缩小规模运行，而这是上线前检查所要求的。

# %% tags=["parameters"]
CASE_STUDY = "us_firm_characteristics"
SEED = 42
# 尽管下文不会读取，这两个名称仍保留在此：测试框架会据此强制使用预览模式并提供工作区。`tests/pm_helpers.py` 中的 `_declares_tier_and_workspace` 会精确查找这一对名称。缺少它们时，标准分支会原地重新生成；这需要 CI 检出中不存在的符号链接。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 在读取任何路径或注册表前先打开研究。在预览等级下，打开研究会激活工作区，并在整个进程范围内重写 `ML4T_OUTPUT_DIR`；若事先构建 `CASE_DIR` 或 `BacktestExplorer`，它们会指向已发布的注册表，而后续操作却会读取预览注册表。研究只打开一次并重复使用——若下方再次调用 `open_study`，就会重新激活工作区；若两次调用的执行等级不同，笔记本会在页面中途静默切换注册表。

# %%
study = open_study(CASE_STUDY, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %%
PRIMARY_LABEL = "fwd_ret_1m"  # setup.yaml primary; benchmark series keyed here
PERIODS_PER_YEAR = 12  # monthly cadence
CASE_DIR = get_case_study_dir(CASE_STUDY)
OUTPUT_DIR = get_output_dir(20, CASE_STUDY)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
set_global_seeds(SEED)

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

explorer = BacktestExplorer(CASE_STUDY)
print(explorer)


# %% [markdown]
# 紧凑格式化器会在面向读者的表格中明确显示注册表中不可用的数值。


# %%
def _fmt_ci(point: float | None, lo: float | None, hi: float | None, fmt: str = ".3f") -> str:
    """格式化为紧凑的 `point [lo, hi]`，并安全处理 NULL。"""
    if point is None:
        return "-"
    p = format(point, fmt)
    if lo is None or hi is None:
        return f"{p} [-, -]"
    return f"{p} [{format(lo, fmt)}, {format(hi, fmt)}]"


# %%
def _fmt(val: float | None, fmt: str = ".4f") -> str:
    return "-" if val is None else format(val, fmt)


# %% [markdown]
# <a id="the-two-derived-tables-this-notebook-reads"></a>
#
# ### 本笔记本读取的两个派生表
#
# `populate_paired_metrics` 接收本笔记本自身的 `PERIODS_PER_YEAR`。其默认值会读取案例声明并解析为相同的 12；因此，在调用处显式传入参数，可以让读者直接看到函数原本会自行解析出的值。此前该调用点将月频案例按 252 的平方根进行年化，这是一个缺陷；显式传值使调用处的频率设定一目了然。
#
# `cohort_metrics` 保存第 3 节用于选择偏差校正的统计量；`backtest_paired_metrics` 保存第 6 节用于封闭留出集的自助法比较结果。二者都从扫描已登记的行派生，而非重新回测；若注册表中缺少它们，本笔记本会在此处计算，以便读者重新生成的注册表也包含这些结果。
#
# 保护检查比总体本身更重要。两项计算都具有幂等性，能够精确复现已存储的数值；但运行计算仍会重写注册表文件，而本案例中所有已发布数值都从该注册表读取。因此，只有本笔记本所需内容缺失时才会运行它们。
#
# “缺失”的定义取决于第 6 节实际读取的闭环数据：一对 `val_rank1_self` 记录，且挑战者是本笔记本解析出的留出回测。这里曾尝试两种较弱的判定方式，但二者都不可靠。验证配对一旦写入，行数就一直非空，因此留出配对永远不会生成。只要曾对任意留出回测（包括已被取代的运行）进行过配对，已存在的基准类型集合也会一直非空；因此，在修正配置后重新运行留出集，表格仍会保留上一代配对，而第 6 节会因缺少 `Incomplete holdout closure pairs` 而报错，保护检查又不会重新填充。此前本案例重新生成留出结果时就发生了这种情况。

# %%
from case_studies.utils.cohort_metrics import compute_and_register
from case_studies.utils.paired_metrics import populate_paired_metrics
from case_studies.utils.uncertainty import ENTIRE_REGISTRY, annualize_per_period_sharpe_fields

_db = CASE_DIR / "run_log" / "registry.db"
# 仅纳入发布者仍认可的预测集。`compute_and_register` 会按预测范围限定 cohort；若不限制，就会基于整个注册表计算：此处有 22 个配置带有多个训练版本，而在 fwd_ret_1m_win 和 fwd_class_1m 完成回测后，候选池增加了约 2,300 次回测。Deflated Sharpe Ratio 的分母包含 K，即试验次数；因此，不限范围的调用会针对与本页所述不同的总体计算校正值。所有已声明标签都保留在范围内——它们在基准阶段竞争，筛选也覆盖全部标签——被排除的只是已取代的版本，而非变体标签。
_live_index = split_unpublished_members(
    study,
    load_prediction_index(CASE_STUDY, split="validation"),
)
LIVE_PREDICTIONS = _live_index.live["prediction_hash"].to_list()
if not LIVE_PREDICTIONS:
    raise RuntimeError(f"no live validation prediction sets for {CASE_STUDY}")
print(f"Live prediction sets: {len(LIVE_PREDICTIONS):,}")
# 在保护检查前先完成解析，因为保护检查针对的是本次留出集，而非一般的留出集。第 6 节会重新解析并核对两次结果是否一致。
# 使用 `resolve_solvent_carrier`，而非单独的版本链解析器：选择结果相同，但前者还会拒绝净值已归零的选中配置。
_lineage = resolve_solvent_carrier(CASE_STUDY)
_expected_holdout = _lineage["holdout_backtest_hash"]
with sqlite3.connect(str(_db)) as _con:
    _tables = {r[0] for r in _con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    _n_cohorts = (
        _con.execute("SELECT count(*) FROM cohort_metrics").fetchone()[0]
        if "cohort_metrics" in _tables
        else 0
    )
    _n_pairs = (
        _con.execute("SELECT count(*) FROM backtest_paired_metrics").fetchone()[0]
        if "backtest_paired_metrics" in _tables
        else 0
    )
    _kinds_present = (
        {
            row[0]
            for row in _con.execute(
                "SELECT DISTINCT benchmark_kind FROM backtest_paired_metrics "
                "WHERE challenger_hash IS ?",
                (_expected_holdout,),
            )
        }
        if "backtest_paired_metrics" in _tables
        else set()
    )
    # 表存在，只能说明表已构建；不能说明它是针对本笔记本报告的总体构建的。将 cohort 限定为当前有效预测后，K 会改变；此前未限定范围的行却仍保留相同枚举值，因此仅检查是否存在的保护逻辑会接受这些行，打印“已存在，无需写入”，并继续使用针对本页未描述总体计算的校正值。若 cohort 成员未记录、其领先预测已退役，或所处阶段仍包含退役预测，则 cohort 为过期；配对的任一侧过期时，该配对也过期。此检查与先实现该逻辑的 `_stale_derived_rows`（位于 `case_studies/etfs/20_strategy_analysis.py`）相同。
    _live_payload = json.dumps(LIVE_PREDICTIONS)
    _stale_cohorts = (
        _con.execute(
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
            (_live_payload,),
        ).fetchone()[0]
        if "cohort_metrics" in _tables
        else 0
    )
    _stale_pairs = (
        _con.execute(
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
            (_live_payload,),
        ).fetchone()[0]
        if "backtest_paired_metrics" in _tables
        else 0
    )
REQUIRED_PAIR_KINDS = {"val_rank1_self", "equal_weight_holdout_side_artifact"}
if (
    _n_cohorts == 0
    or not REQUIRED_PAIR_KINDS.issubset(_kinds_present)
    or _stale_cohorts
    or _stale_pairs
):
    _cohort_counts = compute_and_register(CASE_STUDY, prediction_hashes=LIVE_PREDICTIONS)
# 版本链由外部传入，而非在内部重新推导。若由生成器自行处理，它会按原始 Sharpe 对注册表排序，这就在解析器、本笔记本和成本扫描三个筛选器之外又增加了第四个筛选器；此处它曾选中过期的共形版本，导致配对描述的是本案例并未报告的配置。上方的 cohort 调用限定于 `LIVE_PREDICTIONS`，此处配对则未限定：它从所有已登记预测集中选择。范围在这里明确指定，而非使用默认值；缩小该范围是另一项独立决策。
# `replace_all=False` 使写入保持增量方式，这与本笔记本一直以来的做法相同。
    _paired_rows = populate_paired_metrics(
        CASE_STUDY,
        periods_per_year=PERIODS_PER_YEAR,
        carrier=_lineage,
        prediction_hashes=ENTIRE_REGISTRY,
        replace_all=False,
    )
    _n_cohorts = sum(_cohort_counts[k] for k in ("family", "stagelabel", "label"))
    _n_pairs = sum(1 for row in _paired_rows if "skip" not in row)
    print(f"cohort_metrics: {_n_cohorts} rows; backtest_paired_metrics: {_n_pairs} pairs (written)")
else:
    print(
        f"cohort_metrics: {_n_cohorts} rows; backtest_paired_metrics: {_n_pairs} pairs "
        "(already present, nothing written)"
    )


# %% [markdown]
# <a id="1-handoff-from-model-analysis"></a>
#
# ## §1 从模型分析交接
#
# 策略阶段继承了 `10_model_analysis.py` 第 8 节选出的一个模型。这项选择正是第 3 节 Deflated Sharpe Ratio 和第 6 节留出集闭环需要校正的对象，因此这里会明确说明，而不是视为既定事实。
#
# 该选择规则属于整个流程，而非本笔记本：基准和资产配置阶段中验证集回测 Sharpe 最高者入选。这里不会覆盖该规则；最终入选的家族、配置和标签会从下方解析器读取并打印，而不会在正文中假定。预测集的 IC 是以连续模型分数对连续实际收益计算的。
#
# 三个已声明标签都会回测：配置中指定的主标签 `fwd_ret_1m`、缩尾版本 `fwd_ret_1m_win`，以及分类变体 `fwd_class_1m`。它们都会进入基准阶段竞争，筛选也覆盖全部标签，因此策略阶段使用的标签会从下方解析器读取，而不会假定是主标签。

# %% [markdown]
# 若存在经过校正的共形记录，共享解析器会应用共同支持区间约定：这些候选项比等权基准少一个折，因此直接按登记结果排序，会把部分由窗口较短导致的差异归因于仓位定规模规则。策略只在验证集上选择一次，留出集不参与排序。
#
# 最终选中哪种仓位定规模规则，会从入选运行自身的策略规格中读取，而非预先假定，因为等权基准和配置器变体都是候选项，二者任一都可能胜出。

# %%
rank1 = resolve_solvent_carrier(CASE_STUDY)
TOP_HASH = rank1["val_backtest_hash"]
TOP_PHASH = rank1["val_prediction_hash"]
RANK1_STAGE = rank1["val_stage"]
RANK1_FAMILY = rank1["family"]
RANK1_CONFIG = rank1["config_name"]
RANK1_LABEL = rank1["label"]
COMMON_SUPPORT_SHARPE = rank1["val_sharpe"]
COMMON_SUPPORT_N = rank1["comparison_n_periods"]
COMMON_SUPPORT_START = rank1["comparison_start"]
COMMON_SUPPORT_END = rank1["comparison_end"]

with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as _con:
    _spec = json.loads(
        _con.execute(
            "SELECT spec_json FROM backtest_runs WHERE backtest_hash = ?", (TOP_HASH,)
        ).fetchone()[0]
    )
RANK1_ALLOCATOR = (_spec.get("strategy", {}).get("allocation") or {}).get("method", "equal_weight")
RANK1_TOP_K = int(_spec["strategy"]["signal"]["top_k"])


# %% [markdown]
# 注册表元数据将选中运行及其预测侧 IC 锚定到下游使用的准确验证哈希。


# %%
with sqlite3.connect(str(_db)) as _con:
    _row = _con.execute(
        "SELECT ic_mean_daily, ic_ci_lo, ic_ci_hi, ic_t_hac, ic_p_hac, ic_n_days, "
        "ic_hac_lag, ic_pct_positive "
        "FROM prediction_metrics WHERE prediction_hash = ?",
        (TOP_PHASH,),
    ).fetchone()


# %% [markdown]
# 选择偏差统计来自包含该选中验证运行的家族 cohort。


# %%
with sqlite3.connect(str(_db)) as _con:
    _cohort_row = _con.execute(
        "SELECT k_variants, dsr_raw, dsr_raw_pvalue, dsr_mp, dsr_mp_pvalue, "
        "dsr_er, dsr_er_pvalue, expected_max_sharpe_raw, "
        "expected_max_sharpe_mp, expected_max_sharpe_er, min_trl_periods_raw, "
        "min_trl_periods_mp, min_trl_periods_er, pbo, pbo_n_combinations, "
        "pbo_n_folds, leader_hash, leader_sharpe "
        "FROM cohort_metrics "
        "WHERE cohort_type='family' AND stage=? AND label=? AND family=?",
        (RANK1_STAGE, RANK1_LABEL, RANK1_FAMILY),
    ).fetchone()


# %%
COHORT = (
    {
        "k_variants": _cohort_row[0],
        "dsr_raw": _cohort_row[1],
        "dsr_raw_pvalue": _cohort_row[2],
        "dsr_mp": _cohort_row[3],
        "dsr_mp_pvalue": _cohort_row[4],
        "dsr_er": _cohort_row[5],
        "dsr_er_pvalue": _cohort_row[6],
        "expected_max_sharpe_raw": _cohort_row[7],
        "expected_max_sharpe_mp": _cohort_row[8],
        "expected_max_sharpe_er": _cohort_row[9],
        "min_trl_periods_raw": _cohort_row[10],
        "min_trl_periods_mp": _cohort_row[11],
        "min_trl_periods_er": _cohort_row[12],
        "pbo": _cohort_row[13],
        "pbo_n_combinations": _cohort_row[14],
        "pbo_n_folds": _cohort_row[15],
        "leader_hash": _cohort_row[16],
        "leader_sharpe": _cohort_row[17],
    }
    if _cohort_row is not None
    else None
)


# %%
ic_mean, ic_lo, ic_hi, ic_t, ic_p, ic_ndays, ic_lag, ic_pct = _row

print(f"Rank-1: family={RANK1_FAMILY}, config={RANK1_CONFIG}, label={RANK1_LABEL}")
print(f"        prediction_hash={TOP_PHASH}, backtest_hash={TOP_HASH}")
print(
    f"        common-support Sharpe={COMMON_SUPPORT_SHARPE:.4f}, "
    f"n={COMMON_SUPPORT_N}, {COMMON_SUPPORT_START:%Y-%m-%d} to {COMMON_SUPPORT_END:%Y-%m-%d}"
)
print(
    f"        setup-primary label={PRIMARY_LABEL}; comparisons follow rank-1 label={RANK1_LABEL}."
)
print()
print("Per-decision-time IC (validation, continuous score vs continuous returns):")
print(f"  IC = {_fmt_ci(ic_mean, ic_lo, ic_hi, '.4f')}  (HAC, lag={int(ic_lag)})")
print(f"  t_HAC = {ic_t:.3f}, p_HAC = {ic_p:.3e}")
print(f"  n_days = {int(ic_ndays)}, pct_positive = {ic_pct:.1%}")
print(f"  CI status: {ci_status(ic_lo, ic_hi)}")


# %% [markdown]
# 留出运行由选中验证运行决定，而非另行选择。解析器要求策略规格完全匹配、检查点相同，且训练运行自身的 CV 声明该留出折；因此返回的是 [`15_holdout_predictions`](15_holdout_predictions.ipynb) 重新拟合的模型，并由 [`16_holdout_backtest`](16_holdout_backtest.ipynb) 进行交易，而非在验证折上拟合后又在此评分的模型。放宽规则会让配置器根据留出表现入选，这只是将筛选伪装成评估。


# %%
HO_HASH = select_holdout_self_backtest(CASE_STUDY, TOP_HASH)
if HO_HASH is None:
    raise RuntimeError("No strict-lineage holdout matches the selected validation run.")
if rank1["holdout_backtest_hash"] != HO_HASH:
    raise RuntimeError("Canonical resolver and exact-spec holdout lookup disagree.")

with sqlite3.connect(str(_db)) as _con:
    _holdout_meta = _con.execute(
        "SELECT p.training_hash, t.family, t.config_name, t.label, pm.ic_mean_daily "
        "FROM backtest_runs b "
        "JOIN prediction_sets p ON b.prediction_hash=p.prediction_hash "
        "JOIN training_runs t ON p.training_hash=t.training_hash "
        "JOIN prediction_metrics pm ON p.prediction_hash=pm.prediction_hash "
        "WHERE b.backtest_hash=? AND p.split='holdout'",
        (HO_HASH,),
    ).fetchone()
_HO_TRAINING_HASH, HO_FAMILY, HO_CONFIG, HO_LABEL, HO_IC = _holdout_meta


# %% [markdown]
# 本分析运行前，发布用注册表已准备完毕。两项派生留出比较必须已存在，验证集比较也必须精确指向冻结的验证运行。


# %%
with sqlite3.connect(str(_db)) as _con:
    _holdout_pairs = _con.execute(
        "SELECT benchmark_kind, benchmark_hash FROM backtest_paired_metrics "
        "WHERE challenger_hash=? AND benchmark_kind IN "
        "('val_rank1_self', 'equal_weight_holdout_side_artifact')",
        (HO_HASH,),
    ).fetchall()
_pair_map = {kind: benchmark_hash for kind, benchmark_hash in _holdout_pairs}
if set(_pair_map) != {"val_rank1_self", "equal_weight_holdout_side_artifact"}:
    raise RuntimeError(f"Incomplete holdout closure pairs: {_pair_map}")
if _pair_map["val_rank1_self"] != TOP_HASH:
    raise RuntimeError("Holdout decay is not paired against the frozen validation run.")


# %%
print(
    f"Strict-lineage holdout: {HO_FAMILY}/{HO_CONFIG}, label={HO_LABEL}, "
    f"backtest_hash={HO_HASH}, IC={HO_IC:.4f}"
)

# %% [markdown]
# 上方的 IC 表衡量的是连续预测分数与连续收益之间的信号：HAC 校正后的 CI 状态表示预测优势是否在正向上达到 `excludes_zero_strong`。预测阶段的 IC 如何转化为策略表现，取决于组合集中度：同一 IC 分布在少数股票上，与分布在整个横截面上，会产生不同的 Sharpe。第 3 节会在扫描中的 k 种变体搜索下报告经选择偏差校正的 Sharpe。
#
# 本案例的 `setup.yaml` 中未编码**淘汰条件**。笔记本会在 §9 评估两项通用门槛：(i) 验证集 Sharpe 的 CI 下界 ≥ 0；(ii) 留出策略与等权基准的配对 CI 不在负向排除零。两项结果均报告为通过、部分通过或失败，但都不会被转化为建议。

# %% [markdown]
# <a id="2-search-context-family-comparison-and-lineage-waterfall"></a>
#
# ## §2 搜索背景、家族比较与版本链逐层筛选
#
# 等权基准涵盖完整的家族 × 配置 × 标签网格。下方搜索背景表总结了该分布；随后按家族拆解，并标出选中运行在其中的位置，从而显示搜索规模，而不只展示最大值。

# %% tags=["results"]
ctx = explorer.search_context("signal")
search_table = pl.DataFrame(
    [
        {"metric": "Total baseline backtests", "value": f"{ctx['total']:,}"},
        {"metric": "Mean Sharpe", "value": f"{ctx['mean_sharpe']:.3f}"},
        {"metric": "Median Sharpe", "value": f"{ctx['median_sharpe']:.3f}"},
        {"metric": "P90 Sharpe", "value": f"{ctx['p90_sharpe']:.3f}"},
        {"metric": "% positive Sharpe", "value": f"{ctx['pct_positive']:.1f}%"},
        {"metric": "Top-by-Sharpe in this sweep", "value": f"{ctx['champion_sharpe']:.3f}"},
        {"metric": "Top-by-Sharpe percentile", "value": f"{ctx['champion_percentile']:.1f}%"},
    ]
)
print("Equal-weight baseline search context:")
print(search_table)

# %%
with sqlite3.connect(str(_db)) as _con:
    _famdf = pl.DataFrame(
        _con.execute(
            """
            SELECT
                t.family,
                bm.sharpe,
                bm.max_drawdown,
                bm.sharpe_ci95_lo,
                bm.sharpe_ci95_hi
            FROM backtest_metrics bm
            JOIN backtest_runs b ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t  ON p.training_hash = t.training_hash
            WHERE b.stage = 'signal'
              AND p.split = 'validation'
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """
        ).fetchall(),
        schema=["family", "sharpe", "max_drawdown", "sharpe_ci95_lo", "sharpe_ci95_hi"],
        orient="row",
    )

# 统计仅基于净值未归零的运行，其他运行会单独计数——这与 `11_backtest` 家族表的处理一致，因此两个表不会对同一家族报告不同中位数。净值归零的运行已没有资金继续赚取收益，其 Sharpe 是对不存在的余额进行算术运算，会不合理地影响中位数；若丢弃这些运行却不计数，就会只按幸存者给家族排序。未记录回撤的运行单独计数，因为从未测量的失败不等同于破产。不会按 Sharpe 筛除行：破产运行可能对应空值，而 SQL 若先将其丢弃，`insolvent` 就无法统计它。
_solvent = pl.col("max_drawdown") > -1.0
_solvent_mask = _solvent.fill_null(False)
family_summary = (
    _famdf.group_by("family")
    .agg(
        n=_solvent.sum(),
        insolvent=(pl.col("max_drawdown") <= -1.0).sum(),
        unknown=pl.col("max_drawdown").is_null().sum(),
        sharpe_median=pl.col("sharpe").filter(_solvent_mask).median(),
        sharpe_q25=pl.col("sharpe").filter(_solvent_mask).quantile(0.25),
        sharpe_q75=pl.col("sharpe").filter(_solvent_mask).quantile(0.75),
        sharpe_max=pl.col("sharpe").filter(_solvent_mask).max(),
        pct_positive=(pl.col("sharpe").filter(_solvent_mask) > 0).mean() * 100,
    )
    .sort("sharpe_median", descending=True, nulls_last=True)
)
print("Family-level equal-weight baseline Sharpe summary, over the solvent runs:")
# 此表有九列，超过默认显示宽度；Polars 首先省略的列是中位数，而上文正要求读者将中位数与最大值比较。
with pl.Config(tbl_cols=-1, tbl_width_chars=160):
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
    color=COLORS["blue"],
    ecolor=COLORS["slate"],
    elinewidth=2.0,
    capsize=4,
    label="median with IQR",
)
ax.scatter(maxima, y, marker="x", color=COLORS["amber"], s=60, label="max", zorder=5)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8, linestyle="--")
ax.set_yticks(y)
ax.set_yticklabels(fams)
ax.set_xlabel("Validation Sharpe")
add_message_title(ax, "One family carries the upper tail of the baseline sweep")
ax.invert_yaxis()
ax.legend(loc="lower right", frameon=False)
show_with_alt(
    fig,
    "Validation Sharpe by model family, one row per family: a marker at the median with a bar "
    "spanning the interquartile range, a cross at the family maximum, and a dashed line at zero.",
)

# %% [markdown]
# 此处两个统计量回答不同问题。中位数说明某家族的配置整体是否值得交易；最大值只说明该家族最幸运的一次抽样达到多高，而且无论家族是否有优势，它都会随尝试配置数量增加而上升。若不同家族的四分位距相互重叠，选中运行的优势取决于它在所属家族分布中的位置，而非属于哪个家族。

# %% [markdown]
# 版本链记录了针对选中预测集登记的所有阶段。注册表中的 `signal` 阶段指的是等权基准。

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

print("Lineage stages present for the selected prediction:")
for s, info in lineage.items():
    lo, hi = ci_lo.get(s), ci_hi.get(s)
    print(f"  {s}: hash={info['backtest_hash']}, Sharpe={_fmt_ci(info['sharpe'], lo, hi)}")

missing_stages = [s for s in ("allocation", "cost_sensitivity", "risk_overlay") if s not in lineage]
if missing_stages:
    print()
    print(f"Stage transitions not run for this prediction: {missing_stages}")
    print(
        "  (cost_sensitivity and risk_overlay sweeps exist in the registry but "
        "were registered against different prediction_hashes; cross-prediction "
        "stage transitions are Ch20's lane.)"
    )

# %% [markdown]
# 校正后的共形候选项比等权基准少一个折，因此注册记录的窗口长度并不相同。若直接比较登记的 Sharpe，就会把部分由窗口长度造成的差异归因于仓位定规模规则。下方比较会在精确的时间戳交集上重新计算双方结果；若两者支持区间仍不同，则会报错。
#
# 每种定规模规则各有一行，表示符合条件的总体在该规则下排名最强的候选项；该结果通过排序找出，而非按名称指定。因此无论筛选最终选中哪条规则，比较口径都相同；扫描中新增配置器也会在此增加一行，而不会悄然落在检查范围之外。
#
# 这些候选项来自选择规则本身所使用的总体，而且必须如此：两个比较组都要与选中运行对照，下方检查还要求该运行在其自身定规模规则下排名最强。若使用更广的候选池，可能会将一个从未参与筛选的运行拿来比较，并使检查失败。
#
# 必须排除的是成本敏感性阶段。该阶段每一行都是在成本网格的不同水平下重跑同一策略；因此，零成本行的分数必然高于自身采用声明成本的父级运行。若在此处对这些行排序，就会把成本假设误当作定规模规则。基准家族和包含常量预测折的预测集也会排除，原因与解析器排除它们相同：二者都不具备代表本案例的资格。

# %% tags=["results"]
_ELIGIBLE_STAGES = ("signal", "allocation", "risk_overlay", "holdout")
with sqlite3.connect(str(_db)) as _con:
    _sizing_candidates = _con.execute(
        "SELECT b.backtest_hash, "
        "  COALESCE(json_extract(b.spec_json, '$.strategy.allocation.method'),"
        "           'equal_weight') AS allocator, "
        "  json_extract(b.spec_json, '$.strategy.allocation.calibration_version') AS calibration "
        "FROM backtest_runs b "
        "JOIN backtest_metrics bm ON bm.backtest_hash=b.backtest_hash "
        "JOIN prediction_sets p ON p.prediction_hash=b.prediction_hash "
        "JOIN training_runs t ON t.training_hash=p.training_hash "
        f"WHERE b.stage IN ({', '.join('?' * len(_ELIGIBLE_STAGES))}) "
        "AND p.split='validation' AND bm.sharpe IS NOT NULL "
        "AND t.family != 'benchmark' "
        # 范围与 cohort 校正所使用的当前有效总体相同。若不限定范围，候选池会包含筛选时从未排序过的已取代版本；这些版本会影响共同支持区间的范围，导致比较窗口并非选中运行排序所用的窗口，而图表却会用解析器的周期数标注另一段窗口。
        f"AND p.prediction_hash IN ({', '.join('?' * len(LIVE_PREDICTIONS))})"
        + degenerate_prediction_sql("p.prediction_hash"),
        (*_ELIGIBLE_STAGES, *LIVE_PREDICTIONS),
    ).fetchall()

# 已被取代的共形校准版本不属于候选项；其他定规模规则无需区分版本。当前约定从 `CALIBRATION_VERSION` 读取，而非在此写死：此处曾将 `walk_forward_v2` 指定为严格规则；整个项目切换到 `walk_forward_v3` 后，该字面值不再匹配任何内容，笔记本便以“no conformal candidate is registered”拒绝运行。这个提示会被理解为扫描结果缺失，而实际原因是字符串过时。
#
# 可用的定规模规则从注册表读取，而非在此列出。本单元格曾列出 `equal_weight` 和 `conformal_weighted`，并各建一行比较；但筛选规则涵盖整个配置器扫描。当缩尾标签下的 `score_weighted` 配置排名第 1 时，选中运行所属的规则没有出现在比较表中，于是下方检查因排名口径不一致而拒绝运行。若从与筛选相同的总体读取规则，“该规则下最强”的说法才能反映实际选择，而非本单元格碰巧列出的两条规则。
_method_of = {
    row[0]: row[1]
    for row in _sizing_candidates
    if row[1] != "conformal_weighted" or row[2] == CALIBRATION_VERSION
}
_methods = set(_method_of.values())
if "conformal_weighted" not in _methods:
    raise RuntimeError(
        f"No conformal candidate at the current calibration {CALIBRATION_VERSION!r} is "
        "registered. Re-run 12_portfolio_management: the registry's conformal generation "
        "predates the current contract and cannot be executed."
    )
if "equal_weight" not in _methods:
    raise RuntimeError("No equal-weight baseline candidate is registered.")
if TOP_HASH not in _method_of:
    raise RuntimeError(
        f"The selected run {TOP_HASH} is not in the eligible sizing population, so this "
        "comparison would rank it against candidates the selection never saw."
    )

sizing_ranking = rank_backtests_on_common_support(
    CASE_STUDY,
    sorted(_method_of),
    periods_per_year=PERIODS_PER_YEAR,
)
sizing_ranking = sizing_ranking.with_columns(
    pl.col("backtest_hash").replace_strict(_method_of).alias("method")
)
selection_comparison = (
    sizing_ranking.sort("sharpe", descending=True)
    .group_by("method", maintain_order=True)
    .first()
    .with_columns(
        pl.when(pl.col("backtest_hash") == TOP_HASH)
        .then(pl.col("method") + pl.lit(" (selected)"))
        .otherwise(pl.col("method"))
        .alias("method")
    )
)
if selection_comparison["n_periods"].n_unique() != 1:
    raise RuntimeError("Selection comparison does not have identical period support.")
if TOP_HASH not in selection_comparison["backtest_hash"].to_list():
    raise RuntimeError(
        "The selected run is not the strongest under its own sizing rule on common support, "
        "which means the registered ranking and the common-support ranking disagree."
    )
print("Strongest candidate under each sizing rule, on common support:")
print(selection_comparison.select("method", "backtest_hash", "sharpe", "n_periods", "start", "end"))

# %%
stage_labels = selection_comparison["method"].to_list()
stage_values = selection_comparison["sharpe"].to_numpy()

fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
x = np.arange(len(stage_labels))
bars = ax.bar(
    x,
    stage_values,
    color=[COLORS["blue"], COLORS["amber"]],
    width=0.55,
)
ax.bar_label(bars, labels=[f"{value:.3f}" for value in stage_values], padding=4)
ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
ax.set_xticks(x, stage_labels)
_COMPARISON_N = int(selection_comparison["n_periods"][0])
ax.set_ylabel(f"Validation Sharpe on common {_COMPARISON_N}-month support")
add_message_title(
    ax,
    "Selection reads the peak of each sizing rule, not its average",
    subtitle="Strongest candidate under each rule, recomputed on the shared window",
)
show_with_alt(
    fig,
    "One bar per sizing rule, each labelled with the Sharpe of the strongest candidate under that "
    "rule, recomputed on the months the two rules share.",
)

# %% [markdown]
# 关于此项比较，有两点都成立，第二点并不推翻第一点。
#
# 筛选规则是验证集回测 Sharpe 最高者，此处不会覆盖该规则。上方哪种规则对应的柱形更高，策略阶段就采用哪一种；第 3 节起描述的都是该运行。
#
# 该规则为每个候选项读取一个数值，即其达到的最高值；它不读取该规则在网格其他位置的表现，而 `12_portfolio_management` 恰好测量了这一点。在相同的十个预测和四种集中度下求平均后，共形加权低于等权；在最窄集中度下，共形加权有十次运行中的八次净值为负，而等权只有两次。某规则可以占据单个最高单元格，却仍在整个网格上弱于另一规则；只根据最大值进行的筛选无法区分二者。
#
# 这是根据最大值进行筛选的属性，而非本案例的缺陷；这也是第 3 节报告校正后 Sharpe、第 6 节使用筛选时未见过的留出集进行闭环验证的原因。两项校正都无法恢复筛选时未查看的平均表现；它们只能界定最大值中有多少来自搜索本身。
#
# §5 将成本敏感性扫描解读为资产配置候选群组的摩擦下限，而非本版本链上的阶段变化。

# %% [markdown]
# <a id="3-headline-performance-with-uncertainty"></a>
#
# ## §3 带有不确定性的主要表现
#
# 规格是在共同比较窗口上选出的；随后指标表会报告选中运行完整的验证记录，以及来自 `backtest_metrics` 的分块自助法置信区间。这两个窗口长度不同；上方规格区块会同时打印二者，供读者核对具体差异。
#
# 自助法区块长度用于捕捉收益序列的序列相关性，无需与一个月的调仓步长相同，但不能短于它：若一个区块落在持有期内，重采样就只会在同一仓位内进行，从而低估置信区间要反映的相关性。下方单元格末尾的审计会计算这一关系，而非只作断言；若不满足就会停止笔记本。

# %% tags=["results"]
full = load_backtest_metrics(CASE_STUDY, backtest_hash=TOP_HASH).row(0, named=True)

top_strategy = _spec["strategy"]
top_signal = top_strategy["signal"]
top_allocation = top_strategy.get("allocation") or {}

spec_block = {
    "case_study": CASE_STUDY,
    "family": RANK1_FAMILY,
    "config_name": RANK1_CONFIG,
    "label": RANK1_LABEL,
    "setup_primary_label": PRIMARY_LABEL,
    "signal_method": top_signal.get("method"),
    "allocator": top_allocation.get("method", "equal_weight"),
    "top_k": top_signal.get("top_k"),
    "rebalance_step": setup["labels"]["rebalance_step"][RANK1_LABEL],
    "cost_assumption": "stage-dependent; §5 reports the cost sensitivity curve",
    "cross_stage_rank1_stage": RANK1_STAGE,
    "selection_sharpe_common_support": COMMON_SUPPORT_SHARPE,
    "selection_window_periods": COMMON_SUPPORT_N,
    "full_validation_sharpe": full["sharpe"],
    "full_validation_periods": int(full["n_periods"]),
    "num_trades": int(full["num_trades"]) if full["num_trades"] is not None else None,
    "avg_turnover": full["avg_turnover"],
    "bootstrap_block_length": int(full["bootstrap_block_length"]),
    "bootstrap_n": int(full["bootstrap_n"]),
}
print("Selected run, validation window:")
for k, v in spec_block.items():
    print(f"  {k}: {v}")

_block = int(full["bootstrap_block_length"])
_rstep = setup["labels"]["rebalance_step"][RANK1_LABEL]
if _block < _rstep:
    raise RuntimeError(
        f"bootstrap block is {_block} months against a {_rstep}-month rebalance step. A "
        "block shorter than the holding period resamples inside it, so the confidence "
        "intervals below would understate the serial dependence they exist to carry."
    )
print(
    f"  dependence audit: bootstrap block={_block} months, rebalance step={_rstep} month, "
    "so the block spans at least one holding period"
)


# %% [markdown]
# 使用简洁的行构造辅助函数，使指标表更易读。


# %%
def _row(metric: str, point: str, lo: str, hi: str, status: str) -> dict:
    return {"metric": metric, "point": point, "ci95_lo": lo, "ci95_hi": hi, "status": status}


# %% tags=["results"]
metric_specs = [
    ("Sharpe", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi"),
    ("Sortino", "sortino", "sortino_ci95_lo", "sortino_ci95_hi"),
    ("Annualized return", "cagr", "ann_return_ci95_lo", "ann_return_ci95_hi"),
    ("Max drawdown", "max_drawdown", "max_dd_ci95_lo", "max_dd_ci95_hi"),
    ("Calmar", "calmar", "calmar_ci95_lo", "calmar_ci95_hi"),
]
headline_rows = [
    _row(name, _fmt(full[point]), _fmt(full[lo]), _fmt(full[hi]), ci_status(full[lo], full[hi]))
    for name, point, lo, hi in metric_specs
]
headline_rows.append(_row("PSR p-value (H0: SR <= 0)", _fmt(full["psr_pvalue"]), "-", "-", "n/a"))
# 注册表按单期存储折减 Sharpe 和预期最大 Sharpe。
# 这里将两者年化，与表中的 Sharpe 行使用相同单位。
deflation = annualize_per_period_sharpe_fields(COHORT, PERIODS_PER_YEAR) if COHORT else None

for name, key, p_key, prefix in [
    ("DSR raw", "dsr_raw", "dsr_raw_pvalue", "raw"),
    ("DSR ER (maintainer default)", "dsr_er", "dsr_er_pvalue", "er"),
    ("DSR MP", "dsr_mp", "dsr_mp_pvalue", "mp"),
]:
    point = _fmt(deflation[key]) if deflation else "unavailable"
    status = (
        f"{prefix}_p={COHORT[p_key]:.3f}" if COHORT and COHORT[p_key] is not None else "unavailable"
    )
    headline_rows.append(_row(name, point, "-", "-", status))

headline_rows.extend(
    [
        _row(
            "Expected max Sharpe (ER)", _fmt(deflation["expected_max_sharpe_er"]), "-", "-", "n/a"
        ),
        _row("PBO", _fmt(COHORT["pbo"]), "-", "-", "n/a"),
        _row("k variants (family cohort)", str(int(COHORT["k_variants"])), "-", "-", "n/a"),
    ]
)
headline = pl.DataFrame(headline_rows)
print("Selected strategy, headline metrics with confidence intervals:")
print(headline)

# %% [markdown]
# 下方每个区间都按自身下界和上界绘制，并在区间上标出点估计，而不是从点估计向两侧延伸误差线。若区间包含估计值，两种画法相同；只有不包含时才会不同。按此方式绘制可使该情况正常显示，而不会报错。对于偏态序列，百分位自助法区间不保证包含全样本估计值，因此估计值落在区间外值得报告，但本身并不能证明存在缺陷。此处确实证明了一个缺陷：登记的 Sortino 比率与其自助法区间使用了不同的下行偏差定义，下方打印的说明会指出哪些指标落在自身区间之外。

# %%
ew_val = load_benchmark_metrics(CASE_STUDY, RANK1_LABEL, period="validation")
forest_metrics = [
    ("Sharpe", full["sharpe"], full["sharpe_ci95_lo"], full["sharpe_ci95_hi"]),
    ("Sortino", full["sortino"], full["sortino_ci95_lo"], full["sortino_ci95_hi"]),
    ("Calmar", full["calmar"], full["calmar_ci95_lo"], full["calmar_ci95_hi"]),
]

inverted = [
    f"{name} ({point:.4f} against [{lo:.4f}, {hi:.4f}])"
    for name, point, lo, hi in forest_metrics
    if not (lo <= point <= hi)
]
print(
    "Every estimate lies inside its own interval."
    if not inverted
    else "Outside its own interval, so the estimate and the interval may not be the same "
    f"quantity measured two ways: {'; '.join(inverted)}"
)

fig, ax = plt.subplots(figsize=(8, 4))
y = np.arange(len(forest_metrics))
points = np.array([m[1] for m in forest_metrics])
los = np.array([m[2] for m in forest_metrics])
his = np.array([m[3] for m in forest_metrics])
ax.hlines(y, los, his, color=COLORS["slate"], linewidth=2.0)
ax.scatter(points, y, color=COLORS["blue"], s=49, zorder=3)
ax.axvline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
ax.set_yticks(y)
ax.set_yticklabels([m[0] for m in forest_metrics])
ax.invert_yaxis()
ax.set_xlabel("Risk-adjusted ratio")
_above_zero = sum(1 for _, _, lo, _ in forest_metrics if lo > 0)
add_message_title(
    ax,
    f"{_above_zero} of {len(forest_metrics)} risk-adjusted metrics hold a lower bound above zero"
    if _above_zero < len(forest_metrics)
    else "Every risk-adjusted metric holds a lower bound above zero",
)
show_with_alt(
    fig,
    "One row per risk-adjusted metric, each a point estimate on a horizontal line spanning its "
    "interval, against a dashed line at zero.",
)

# %%
strat_returns_path = CASE_DIR / "run_log" / "backtest" / TOP_HASH / "daily_returns.parquet"
strat_df = (
    pl.read_parquet(strat_returns_path)
    .sort("timestamp")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select(pl.col("ts"), pl.col("daily_return").alias("strategy"))
)

bench_val = (
    load_benchmark_returns(CASE_STUDY, RANK1_LABEL, period="validation")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select(pl.col("ts"), pl.col("ew_return").alias("benchmark"))
)

aligned = strat_df.join(bench_val, on="ts", how="inner").sort("ts")
print(
    f"Validation overlay window: {aligned['ts'].min()} → {aligned['ts'].max()}, n={aligned.height}"
)

# %% [markdown]
# 上方报告了验证集 Sharpe CI 及其 `ci_status` 分类。PSR 的 p 值检验 H0：Sharpe ≤ 0；上方 DSR 的不同版本（raw / MP / ER）报告了家族 cohort 中 k_variants 次搜索后的选择偏差校正结果，其中 ER 是维护者推荐的默认版本。PBO 是通过 CSCV 对逐折 Sharpe 矩阵计算的回测过拟合概率；第 6 节的验证集→留出集闭环提供独立的样本外检查。
#
# 累计收益图将验证期策略走势与等权股票池对比。纵轴是美元中性的多空结构按月收益连乘后的结果，因此在十年期末呈现的是算术上可得、实际却未必可实现的数值：它假设每月收益都按相同杠杆再投资，且没有容量限制或借券约束。主要年化收益 CI 也继承了这一假设。第 5 节会将毛收益表现与实施摩擦对照。

# %% [markdown]
# <a id="second-benchmark-fama-french-market"></a>
#
# ### 第二个基准：Fama-French 市场组合
#
# 等权股票池是策略内部基准（对相同股票进行不择时配置）。Fama-French 市场序列（Mkt-RF + RF）是经典的学术外部基准——所有横截面异常策略都会隐含地与之比较。它与策略的月度频率直接匹配。相对于市场的 beta 可以衡量多空组合是否实现了名义上的市场中性。

# %%
ff_m = load_ff_market_returns(
    start=aligned["ts"].min(),
    end=aligned["ts"].max(),
    frequency="monthly",
)
ff_aligned = align_external_benchmark_monthly(
    aligned.select("ts", "strategy"),
    ff_m,
    timestamp_col="ts",
)
ff_diag = compute_benchmark_diagnostics(
    ff_aligned["strategy"].to_numpy(),
    ff_aligned["benchmark_return"].to_numpy(),
    PERIODS_PER_YEAR,
)
ew_diag = compute_benchmark_diagnostics(
    aligned["strategy"].to_numpy(),
    aligned["benchmark"].to_numpy(),
    PERIODS_PER_YEAR,
)

# %% tags=["results"]
benchmark_table = pl.DataFrame(
    [
        {
            "benchmark": "EW universe (validation)",
            "n_periods": ew_diag["n"],
            "info_ratio": _fmt(ew_diag["info_ratio"], ".3f"),
            "beta": _fmt(ew_diag["beta"], ".3f"),
            "correlation": _fmt(ew_diag["correlation"], ".3f"),
            "tracking_error": _fmt(ew_diag["tracking_error"], ".3f"),
        },
        {
            "benchmark": "FF-market (Mkt-RF + RF, monthly)",
            "n_periods": ff_diag["n"],
            "info_ratio": _fmt(ff_diag["info_ratio"], ".3f"),
            "beta": _fmt(ff_diag["beta"], ".3f"),
            "correlation": _fmt(ff_diag["correlation"], ".3f"),
            "tracking_error": _fmt(ff_diag["tracking_error"], ".3f"),
        },
    ]
)
print("Strategy diagnostics vs benchmarks:")
print(benchmark_table)

# %% [markdown]
# <a id="sub-period-decomposition-5-year-buckets"></a>
#
# ### 分时期拆解（按 5 年分桶）
#
# 汇总 Sharpe 是整个验证窗口的平均值，会掩盖收益是持续取得还是集中出现在某一段时间。下方分桶将验证期拆成两个大约五年的窗口，并将留出集并列展示。留出集通过冻结训练链中唯一匹配完整策略规格的方式解析，与第 6 节配对闭环所用规则相同。

# %% tags=["results"]
ho_panel = (
    pl.read_parquet(CASE_DIR / "run_log" / "backtest" / HO_HASH / "daily_returns.parquet")
    .sort("timestamp")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select("ts", pl.col("daily_return").alias("strategy"))
)
bench_ho = (
    load_benchmark_returns(CASE_STUDY, RANK1_LABEL, period="holdout")
    .with_columns(pl.col("timestamp").cast(pl.Date).alias("ts"))
    .select("ts", pl.col("ew_return").alias("benchmark"))
)
ho_aligned = (
    ho_panel.join(bench_ho, on="ts", how="inner").sort("ts")
    if ho_panel.height > 0
    else pl.DataFrame()
)

val_buckets = [
    ("2006-2010 (val)", _dt.date(2006, 1, 1), _dt.date(2010, 12, 31)),
    ("2011-2015 (val)", _dt.date(2011, 1, 1), _dt.date(2015, 12, 31)),
]
val_table = compute_subperiod_diagnostics(
    aligned,
    val_buckets,
    periods_per_year=PERIODS_PER_YEAR,
)
ho_table = (
    compute_subperiod_diagnostics(
        ho_aligned,
        [("2016 (ho)", _dt.date(2016, 1, 1), _dt.date(2016, 12, 31))],
        periods_per_year=PERIODS_PER_YEAR,
    )
    if ho_aligned.height > 0
    else pl.DataFrame()
)
subperiod_table = pl.concat([val_table, ho_table]) if ho_table.height > 0 else val_table
print("Sub-period decomposition (validation 5y buckets + holdout):")
print(subperiod_table)

# %% [markdown]
# <a id="4-risk-and-drawdown-analysis"></a>
#
# ## §4 风险与回撤分析
#
# 风险指标使用验证期策略收益，并与验证期等权基准配对比较。主要置信区间和尾部风险结果涵盖实质性风险特征；若有 `backtest_fold_metrics`，则逐折拆解可定位交叉验证各折中的实际 Sharpe。

# %% tags=["results"]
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
tail_table = pl.DataFrame(
    [
        {"metric": "Volatility (ann.)", "value": f"{full['volatility']:.4f}"},
        {"metric": "VaR 95% (period)", "value": f"{full['var_95']:.4f}"},
        {"metric": "CVaR 95% (period)", "value": f"{full['cvar_95']:.4f}"},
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
print(f"Per-fold breakdown: {fold_df.height} rows.")
if fold_df.is_empty():
    print(
        "  (Empty - fold writer did not register fold metrics for this "
        "lineage. Headline CI in §3 stands in for fold variance.)"
    )
else:
    print(fold_df.select("fold_id", "sharpe", "max_drawdown", "n_days"))

# %% [markdown]
# 最大回撤是策略实际经历的最严重峰谷跌幅，规划时应依据其置信区间下界：该值表示同等长度运行中合理可能出现的跌幅；若部署资本足以应对点估计却无法承受下界，就属于资本不足。年化波动率采用美元中性杠杆假设；尾部峰度和尾部比率则描述实际分布的对称程度。

# %% [markdown]
# <a id="4b-inline-diagnostic-panels"></a>
#
# ## §4b 行内诊断图
#
# 条件允许时，第 8 节会生成独立的 tear sheet HTML（Plotly Dash 多标签页应用最适合展示该设计）。为便于行内检查，我们从验证集 `PortfolioAnalysis` 中提取诊断库的核心面板。本案例**无法**提供以交易为条件的图表——IC 时间序列、十分位收益、预测与交易对齐——因为此处使用的向量化回测器会输出 `daily_returns.parquet` 和 `weights.parquet`，但没有 `trades.parquet`；而构建独立 tear sheet HTML 所需的桥接层 `BacktestProfile` 需要逐笔成交数据，以生成机器学习诊断图。按照策略分析规范，我们不会合成成交记录。第 3 节的 IC 分析（森林图）和第 6 节的配对留出集分析可作为替代；下方的收益分布和风险图则补全行内展示。

# %% [markdown]
# **累计收益。** 验证窗口内策略权益与等权股票池对照。

# %%
fig_cum = plot_cumulative_returns(pa, benchmark_label="EW universe")
fig_cum.update_layout(title="The selected strategy compounds ahead of the universe benchmark")
fig_cum.show()

# %% [markdown]
# **年度收益。** 按日历年度展示策略与基准收益柱形图。

# %%
fig_annual = plot_annual_returns_bar(pa, benchmark_label="EW universe")
fig_annual.update_layout(title="The strategy posts gains in every observed validation year")
fig_annual.show()

# %% [markdown]
# **月度收益热图。** 按年份 × 月份展示收益。

# %%
fig_monthly = plot_monthly_returns_heatmap(pa)
fig_monthly.update_layout(title="Gains persist across most validation months")
fig_monthly.show()

# %% [markdown]
# **收益分布。** 月收益直方图叠加正态分布曲线，补充 §4 的尾部比率表。

# %%
fig_dist = plot_returns_distribution(pa)
fig_dist.update_layout(title="Monthly returns are right-skewed with contained losses")
fig_dist.update_xaxes(title_text="Monthly return")
for annotation, y_position in zip(fig_dist.layout.annotations, [0.92, 0.78], strict=False):
    annotation.update(y=y_position, yshift=0)
fig_dist.show()

# %% [markdown]
# **回撤水下图。** 展示策略序列的水下曲线，供与 §4 的最大回撤数值对照。

# %%
fig_underwater = plot_drawdown_underwater(pa)
fig_underwater.update_layout(title="Underwater depth and time spent below the prior peak")
fig_underwater.show()

# %% [markdown]
# **滚动 Sharpe。** 12 个月和 36 个月滚动 Sharpe 用于定位实际 Sharpe 何时取得。

# %%
fig_rolling = plot_rolling_sharpe(pa, windows=[12, 36])
for trace, label in zip(fig_rolling.data, ["12 months", "36 months"], strict=False):
    trace.name = label
fig_rolling.update_layout(title="Performance persists across 12- and 36-month windows")
fig_rolling.show()

# %% [markdown]
# **尾部风险面板。** 在两个常用置信水平下展示风险价值与条件风险价值，并与经验尾部分布对照。

# %%
fig_tail = plot_tail_risk_analysis(strat_arr)
_var_99 = float(np.quantile(strat_arr, 0.01))
for annotation, y_position in zip(
    fig_tail.layout.annotations,
    [0.96, 0.82, 0.68, 0.54],
    strict=False,
):
    annotation.update(y=y_position, yanchor="middle")
fig_tail.update_layout(
    title="Monthly loss quantiles against the fitted normal tail",
    height=650,
    margin={"b": 70, "l": 60, "r": 30, "t": 80},
)
fig_tail.show()

# %% [markdown]
# <a id="5-friction-budget--cost-sensitivity"></a>
#
# ## §5 摩擦预算与成本敏感性
#
# 月频多空股票策略的换手有限，但成本敞口翻倍（多头腿 + 空头腿），且空头腿还需支付借券成本。摩擦预算分两层评估：
#
# 1. **注册表成本扫描**——cost_sensitivity 阶段会在声明成本网格的每个水平重新运行选中策略，其他设置保持不变。因此，下方曲线反映的是这一策略对摩擦成本的响应，而非多个配置之间的价差。`setup.yaml` 声明 `cost_sensitivity: 1`，所以只扫描一条版本链，每个成本水平对应一个 Sharpe。
# 2. **贴近微盘股的扩展网格**——多头和空头都集中于小盘低流动性股票，资产类别平均价差会低估实际执行成本；扩展网格（单边成本最高 500 bps）和换手率叠加分析会展示实际入选股票所对应的部署成本区间。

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
              AND b.prediction_hash = ?
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """,
            (TOP_PHASH,),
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


# %%
def _cost_bps(spec_str: str) -> float:
    spec = json.loads(spec_str)
    bc = spec.get("backtest_config", {})
    comm = bc.get("commission", {}) or {}
    slip = bc.get("slippage", {}) or {}
    return float((comm.get("rate", 0) + slip.get("rate", 0)) * 10000)


cost_df = cost_df.with_columns(
    pl.col("spec_json").map_elements(_cost_bps, return_dtype=pl.Float64).alias("cost_bps")
)
# 此处为空表示成本阶段扫描的版本链不同于上方选中的版本链。这是两条选择路径之间的分歧，而非扫描缺失；必须停止，而不是绘制空坐标轴。
if cost_df.is_empty():
    raise RuntimeError(
        f"No cost_sensitivity run is registered against the selected prediction "
        f"{TOP_PHASH}. The cost notebook swept a different lineage, so its curve does "
        "not describe the strategy this section reports."
    )
cost_curve = cost_df.select("cost_bps", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi").sort(
    "cost_bps"
)
print("Cost sensitivity of the selected strategy (validation):")
with pl.Config(tbl_rows=cost_curve.height):
    print(cost_curve)

# %%
cost_range = setup["costs"]["per_leg_cost_bps_range"]
fig, ax = plt.subplots(figsize=(9, 4))
xs = cost_curve["cost_bps"].to_numpy()
ax.fill_between(
    xs,
    cost_curve["sharpe_ci95_lo"].to_numpy(),
    cost_curve["sharpe_ci95_hi"].to_numpy(),
    alpha=0.18,
    color=COLORS["slate"],
    label="bootstrap confidence interval",
)
ax.plot(
    xs,
    cost_curve["sharpe"].to_numpy(),
    color=COLORS["blue"],
    linewidth=1.4,
    label="Sharpe, net of the charge",
)
ax.axhline(0, color=COLORS["neutral"], linewidth=0.8, linestyle="--")
ax.axvspan(
    cost_range[0],
    cost_range[1],
    color=COLORS["amber"],
    alpha=0.10,
    label=f"protocol per-leg cost ({cost_range[0]}-{cost_range[1]} bps)",
)
ax.set_xlabel("Per-leg cost (bps)")
ax.set_ylabel("Sharpe (validation)")
add_message_title(
    ax,
    "Sharpe declines slowly across the whole declared cost grid",
    subtitle="Validation months; the strategy is unchanged, only what it pays to trade",
)
ax.legend(loc="best", fontsize=8, frameon=False)
show_with_alt(
    fig,
    "Validation Sharpe against the per-leg cost charged, with a shaded bootstrap interval around "
    "the path, a dashed line at zero, and the protocol's declared cost range shaded along the "
    "horizontal axis.",
)

# %% tags=["results"]
_crossed = cost_curve.filter(pl.col("sharpe_ci95_lo") <= 0).sort("cost_bps")
if _crossed.height == cost_curve.height:
    print("The Sharpe CI lower bound is at or below zero at every level of the grid.")
elif _crossed.is_empty():
    print(
        f"The Sharpe CI lower bound is above zero at every level up to "
        f"{cost_curve['cost_bps'].max():.0f} bps, the top of the grid, so the level at "
        "which it would cross lies outside the range swept."
    )
else:
    # 应报告置信区间首次触及零的成本水平，而非此前最后一个仍高于零的水平。两者是相邻网格点；将前一个水平报告为盈亏平衡点，会把策略可承受的成本高估一个网格步长。
    _first = _crossed["cost_bps"][0]
    _below = cost_curve.filter(pl.col("cost_bps") < _first)["cost_bps"]
    _last_ok = f"{_below.max():.0f}" if _below.len() else "none"
    print(
        f"The Sharpe CI lower bound first reaches zero at {_first:.0f} bps per leg; the "
        f"highest level still clear of it is {_last_ok} bps. The crossing lies between "
        "those two, and the grid does not resolve it more finely."
    )

print(
    f"Protocol per-leg cost: {cost_range} bps. "
    f"Borrow note: {setup['costs'].get('borrow_cost_note', '-')}. "
    f"Era note: {setup['costs'].get('era_note', '-')}."
)
print("See Chapter 18 for transaction-cost framework details.")

# %% [markdown]
# 上方打印的是盈亏平衡点所在的区间，而非单个成本水平：置信区间首次触及零的成本水平，以及仍明确高于零的最高成本水平。交叉点位于二者之间；仅有 11 个水平的网格无法确定其准确位置。若没有任何水平触及零，打印信息会如实说明；这只能表明交叉点在测试范围之外，并未给出具体成本。
#
# 成本下降缓慢的原因是换手率，而非成本假设本身：组合每月在固定数量股票中调仓，每期只替换部分持仓；成本按实际交易量支付，因此收益侵蚀随往返成本 × 换手率变化，而不只取决于价差。
#
# 这条曲线回答的是：若按资产类别平均价差支付经纪费用，是否会耗尽策略优势。它无法回答策略实际交易的价差是否就是该水平；下一小节将说明情况并非如此。

# %% [markdown]
# <a id="illiquidity-profile-of-selected-stocks"></a>
#
# ### 入选股票的流动性特征
#
# 资产配置权重说明了每月实际持有哪些股票。将权重与准备好的特征面板连接，即可描述实际组合的流动性；这个过程不会根据实现收益排序，因为连接键是策略建立的持仓，而非该持仓之后取得的收益。

# %%
_attr_returns_path = strat_returns_path
_strategy_rets = pd.Series(
    pl.read_parquet(_attr_returns_path).sort("timestamp")["daily_return"].to_numpy(),
    index=pd.to_datetime(
        pl.read_parquet(_attr_returns_path).sort("timestamp")["timestamp"].to_list()
    ),
    name="strategy",
)
_start = str(_strategy_rets.index.min().date())
_end = str(_strategy_rets.index.max().date())

_liq_features = ["LME", "Spread", "LTurnover", "IdioVol"]
_weights_path = CASE_DIR / "run_log" / "backtest" / TOP_HASH / "weights.parquet"
_weights = pl.read_parquet(_weights_path).select(
    pl.col("timestamp").cast(pl.Date),
    pl.col("symbol").cast(pl.String),
    "weight",
)
_features = (
    pl.scan_parquet(CASE_DIR / "features" / "financial.parquet")
    .select(
        pl.col("timestamp").cast(pl.Date),
        pl.col("symbol").cast(pl.String),
        *_liq_features,
    )
    .filter(pl.col("timestamp").is_in(_weights["timestamp"].unique().implode()))
    .collect()
)
_selected = _weights.join(_features, on=["timestamp", "symbol"], how="inner", validate="m:1")
if _selected.height != _weights.height:
    raise RuntimeError("Every realized portfolio weight must match one prepared feature row.")

# %% tags=["results"]
_selected_long = _selected.with_columns(
    pl.when(pl.col("weight") > 0).then(pl.lit("Long")).otherwise(pl.lit("Short")).alias("segment")
).unpivot(index="segment", on=_liq_features, variable_name="feature", value_name="value")
_universe_long = _features.unpivot(
    on=_liq_features, variable_name="feature", value_name="value"
).with_columns(pl.lit("Universe").alias("segment"))
_liq_df = (
    pl.concat([_selected_long, _universe_long], how="diagonal")
    .group_by("segment", "feature")
    .agg(pl.col("value").mean().alias("mean"))
    .sort("feature", "segment")
)
print("Actual-weight liquidity profile (rank-normalized features):")
_liq_df

# %%
_liq_wide = _liq_df.pivot(on="segment", index="feature", values="mean")
_x = np.arange(len(_liq_features))
fig_liq, ax_liq = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
for _offset, (_segment, _color) in enumerate(
    [("Long", COLORS["blue"]), ("Short", COLORS["copper"]), ("Universe", COLORS["neutral"])]
):
    _values = [
        _liq_wide.filter(pl.col("feature") == feature)[_segment][0] for feature in _liq_features
    ]
    ax_liq.bar(_x + (_offset - 1) * 0.24, _values, 0.24, label=_segment, color=_color)
ax_liq.axhline(0, color=COLORS["slate"], linewidth=0.8)
ax_liq.set_xticks(_x, _liq_features)
ax_liq.set_ylabel("Mean rank-normalized feature")
add_message_title(ax_liq, "The strategy holds smaller and harder-to-trade names")
ax_liq.legend(frameon=False, ncol=3)
show_with_alt(
    fig_liq,
    "Mean rank-normalized size, spread, turnover and idiosyncratic-volatility features, drawn as "
    "one bar per feature for the long leg, the short leg and the universe.",
)

# %% [markdown]
# LME 为负表示公司规模较小；Spread、LTurnover 和 IdioVol 为正则表示交易执行更困难。图表在实际持仓上测量这些属性；它不会根据未来收益推断持仓，也不会把标准化特征转换为基点。

# %% [markdown]
# <a id="extended-cost-grid-micro-cap-realistic"></a>
#
# ### 扩展成本网格（贴近微盘股）
#
# 注册表中的 cost_sensitivity 阶段将每条腿的成本上限设为 50 bps；因此我们将网格扩展到贴近微盘股的价差，并用明确的换手率 × 成本乘积缩放策略月度毛收益。这是将 Avramov、Cheng 和 Metzker（2020）的批评应用于本案例：若机器学习盈利能力按股票池平均价差衡量，那么一旦将实际入选股票的交易限制计入成本，盈利能力可能会下降。

# %%
_turnover_pcts = [0.10, 0.25, 0.50, 0.75, 1.00]
_cost_bps_extended = [0, 10, 50, 100, 200, 300, 500]
_grid_ext = []

for turnover in _turnover_pcts:
    for cost_bps in _cost_bps_extended:
        cost_per_period = turnover * 2 * (cost_bps / 10_000)
        adj_rets = _strategy_rets - cost_per_period
        sharpe_adj = (
            float(adj_rets.mean() / adj_rets.std() * np.sqrt(PERIODS_PER_YEAR))
            if adj_rets.std() > 0
            else 0.0
        )
        _grid_ext.append(
            {
                "turnover_pct": turnover,
                "cost_bps": cost_bps,
                "sharpe": sharpe_adj,
                "annual_drag": cost_per_period * PERIODS_PER_YEAR,
            }
        )

_ext_df = pd.DataFrame(_grid_ext)
_ext_heat = _ext_df.pivot(index="turnover_pct", columns="cost_bps", values="sharpe")

# %%
_cost_cmap = LinearSegmentedColormap.from_list("ml4t_cost", ml4t_diverging())

fig_ext, ax_ext = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
im = ax_ext.imshow(
    _ext_heat.values,
    cmap=_cost_cmap,
    aspect="auto",
    vmin=min(0, _ext_heat.values.min()),
    vmax=_ext_heat.values.max(),
)
ax_ext.set_xticks(range(len(_cost_bps_extended)))
ax_ext.set_xticklabels([f"{c}" for c in _cost_bps_extended])
ax_ext.set_yticks(range(len(_turnover_pcts)))
ax_ext.set_yticklabels([f"{t:.0%}" for t in _turnover_pcts])
ax_ext.set_xlabel("One-way cost (bps)")
ax_ext.set_ylabel("Monthly turnover")
add_message_title(ax_ext, "Micro-cap costs bind before the universe-mean grid does")
for i in range(len(_turnover_pcts)):
    for j in range(len(_cost_bps_extended)):
        val = _ext_heat.values[i, j]
        color = "white" if val < 0.5 else "black"
        ax_ext.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9, color=color)
fig_ext.colorbar(im, ax=ax_ext, label="Sharpe (validation, post-friction)", shrink=0.8)
show_with_alt(
    fig_ext,
    "Heatmap of validation Sharpe over monthly turnover against one-way cost in basis points, "
    "each cell annotated with its value and shaded on a diverging scale.",
)

# %% tags=["results"]
print("Extended turnover × cost sensitivity (Sharpe ratios):")
pl.from_pandas(_ext_heat.reset_index())

# %%
for turnover in _turnover_pcts:
    row = _ext_df[_ext_df["turnover_pct"] == turnover].sort_values("cost_bps")
    positive = row[row["sharpe"] > 0]
    if positive.empty:
        print(f"  Turnover {turnover:.0%}: negative at all cost levels")
    elif len(positive) < len(row):
        max_cost = int(positive.iloc[-1]["cost_bps"])
        print(f"  Turnover {turnover:.0%}: positive up to {max_cost} bps one-way")
    else:
        print(
            f"  Turnover {turnover:.0%}: positive at all levels "
            f"(max tested: {_cost_bps_extended[-1]} bps)"
        )

# %% [markdown]
# 上方网格是一组情景，而非成本估计：这里没有测量该组合实际支付了多少费用。每个单元格都假设一个换手率和单边成本，再计算相应的 Sharpe；具体假设由读者提供。该网格用于找出结果在哪些条件下不再成立，反映的是策略属性，而非预测具体数值。
#
# §9 的两道门槛都不读取该网格，因此这里不会改变门槛结论。它提示了容量限制：部署时可以将股票池限制为流动性高于阈值的股票，但这也会缩小策略试图捕捉的多空价差；或者把毛收益视为这组特征所能提取收益的上限。第 18 章会介绍如何将该网格转化为决策所需的交易成本框架。

# %% [markdown]
# <a id="6-holdout-closure-with-paired-bootstrap"></a>
#
# ## §6 通过配对自助法完成留出集闭环
#
# 留出集包含一个日历年的月度观测。样本量如此之少，无论效应大小，配对自助法区间都会较宽；因此，此处置信区间覆盖零，只能说明该窗口无法区分差异，并不表示差异不存在。本节正是为了避免相反的误读。
#
# 两项配对检验用于完成本案例。第一项将训练沿袭中与选中运行的完整策略规格唯一匹配的留出回测，与同一运行的验证记录比较：Sharpe 是否保持？第二项将该留出回测与留出窗口中的等权基准比较：筛选股票是否优于持有整个股票池？
#
# 两项数值都来自 `backtest_paired_metrics`，该函数对两组收益序列联合进行自助抽样。它们都不是用验证集 Sharpe 减去留出集 Sharpe 得到的：这种差值没有置信区间，两个窗口的抽样误差也不会相互抵消。

# %%
print(f"Selected validation backtest: {TOP_HASH}")
print(f"Holdout mate hash:       {HO_HASH}")
print(f"Selected strategy: {RANK1_FAMILY}/{RANK1_CONFIG}/{RANK1_LABEL}, {RANK1_ALLOCATOR}")

ho_full = load_backtest_metrics(CASE_STUDY, backtest_hash=HO_HASH).row(0, named=True)
val_full = full

# %%
val_ho_pair = load_paired_metrics(
    CASE_STUDY,
    challenger_hash=HO_HASH,
    benchmark_kind="val_rank1_self",
)
if val_ho_pair.is_empty():
    raise RuntimeError("Missing required val_rank1_self paired metric.")
if val_ho_pair.height != 1 or val_ho_pair["benchmark_hash"].item() != TOP_HASH:
    raise RuntimeError("Validation-to-holdout pair does not identify the frozen run exactly.")
vh = val_ho_pair.row(0, named=True)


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
        "diff (h-v)": _fmt(diff, ".4f") if diff is not None else "-",
        "diff CI95": f"[{_fmt(lo, '.4f')}, {_fmt(hi, '.4f')}]" if lo is not None else "-",
        "p-value": _fmt(p, ".4f") if p is not None else "-",
    }


# %%
val_ho_rows = [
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
]

# %% tags=["results"]
val_ho_rows.extend(
    [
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
val_ho_table = pl.DataFrame(val_ho_rows)
print("Validation to holdout, paired bootstrap, the selected run against itself:")
print(val_ho_table)
print(f"prob_challenger_wins: {vh['prob_challenger_wins']:.3f}")
print(f"CI status (Sharpe diff): {ci_status(vh['sharpe_diff_ci95_lo'], vh['sharpe_diff_ci95_hi'])}")
print()
print(
    f"Note: validation has {int(val_full['n_periods'])} monthly observations; "
    f"holdout has {int(ho_full['n_periods'])}. The "
    "populator's `_min_paired_n(ppy=12)` floor of 6 admits this pair; CI "
    "width reflects the 12-period truncated draw."
)

# %% tags=["results"]
ho_vs_ew = load_paired_metrics(
    CASE_STUDY,
    challenger_hash=HO_HASH,
    benchmark_kind="equal_weight_holdout_side_artifact",
)
if ho_vs_ew.is_empty():
    raise RuntimeError("Missing required equal_weight_holdout_side_artifact pair.")
he = ho_vs_ew.row(0, named=True)

ew_ho = load_benchmark_metrics(CASE_STUDY, RANK1_LABEL, period="holdout")
print("Holdout strategy vs holdout EW universe:")
print(f"  strategy Sharpe:    {ho_full['sharpe']:.3f}")
print(f"  EW Sharpe:          {ew_ho['sharpe']:.3f}")
print(
    "  diff Sharpe: "
    f"{_fmt_ci(he['sharpe_diff'], he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}"
)
print(f"  p_value:                {he['p_value']:.4f}")
print(f"  prob_challenger_wins:   {he['prob_challenger_wins']:.3f}")
print(
    f"  info_ratio (strategy vs EW): "
    f"{_fmt_ci(he['info_ratio'], he['info_ratio_ci95_lo'], he['info_ratio_ci95_hi'])}"
)
print(f"  CI status: {ci_status(he['sharpe_diff_ci95_lo'], he['sharpe_diff_ci95_hi'])}")

# %% [markdown]
# **衰减结果解读。** 按检验定义的顺序阅读上方两张表。第一行是在两个时段之间比较策略自身：点估计接近零意味着 Sharpe 得以保持，而置信区间说明一年窗口是否足以作出判断。第二行则将策略与留出窗口内的等权股票池比较。
#
# 在如此短的窗口中，若置信区间覆盖零，恰当的结论是留出集无法分辨二者。它既不能证明策略发生衰减，也不能证明策略保持稳定。状态列会标明每行属于哪种情况，但两者都不能作为策略优势存在的证据。

# %% [markdown]
# <a id="7-benchmark-aware-diagnostics"></a>
#
# ## §7 基于基准的诊断
#
# 第一层通过 `PortfolioAnalysis` 与等权股票池对照，报告通用的 alpha/beta/IR 特征。第二层为权益因子归因（FF5+MOM），适用于本股票类案例；此外还加入随机组合安慰剂基准，以区分由信号驱动的因子暴露和由股票池驱动的暴露。

# %% tags=["results"]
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
print("Layer 1: the selected run against the validation equal-weight universe:")
print(attr_df)

# %% [markdown]
# <a id="layer-2---ff5mom-factor-attribution"></a>
#
# ### 第二层——FF5+MOM 因子归因
#
# 此特征集中的许多公司特征本身就是 FF5+MOM 因子的代理变量或组成部分：账面市值比、营业盈利能力、资产增长和动量同时出现在两边。因此，基于这些特征拟合的模型可能只是在复现因子组合，而非发现因子之外的信息。回归会衡量这些共同因子覆盖了策略收益的多少，以及是否仍有残差。

# %%
_factors = load_factor_data(start=_start, end=_end)
_reg = run_factor_regression(
    _strategy_rets, _factors, model="ff5_mom", hac_lags=4, dollar_neutral=True
)

print(f"""
FF5+MOM regression (HAC, lags=4):
Observations:     {_reg["n_obs"]}
Strategy Sharpe:  {_reg["strategy_sharpe"]:+.2f}
Residual Sharpe:  {_reg["residual_sharpe"]:+.2f}
R²:               {_reg["r_squared"]:.3f}
Alpha (ann.):     {_reg["alpha_annualized"]:+.1%} (t={_reg["alpha_t_stat"]:.2f}, p={_reg["alpha_p_value"]:.3f})
""")

print("Factor betas:")
for factor, beta in _reg["betas"].items():
    t = _reg["t_stats"][factor]
    sig = "*" if _reg["p_values"][factor] < 0.05 else ""
    print(f"  {factor:8s}: {beta:+.4f}  (t={t:+.2f}){sig}")

# %%
_rolling = compute_rolling_exposures(
    _strategy_rets, _factors, model="ff5_mom", window=36, dollar_neutral=True
)
fig_roll = plot_rolling_exposures(
    _rolling, title="Common-factor exposures vary across 36-month windows"
)
for _ax in fig_roll.axes:
    _ax.xaxis.set_major_locator(mdates.YearLocator(2))
    _ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _ax.tick_params(axis="x", rotation=35)
show_with_alt(
    fig_roll,
    "One panel per common factor plus annualized alpha, each tracing its 36-month rolling "
    "estimate over time against a dashed line at zero.",
)

# %%
fig_attr = plot_attribution_waterfall(_reg, title="Most validation performance remains residual")
fig_attr.axes[0].set_ylim(top=3.1)
fig_attr.axes[0].legend(loc="upper left", frameon=False)
show_with_alt(
    fig_attr,
    "One bar per common factor plus a residual bar, each sized by that term's contribution to "
    "Sharpe, with a dashed line at the strategy's total Sharpe.",
)

# %% tags=["results"]
_boot = compute_bootstrap_ci(
    _strategy_rets,
    _factors,
    model="ff5_mom",
    n_boot=1000,
    block_size=4,
    dollar_neutral=True,
    seed=SEED,
)

if _boot.get("n_boot", 0) > 0:
    print(f"Bootstrap CIs (n={_boot['n_boot']}, block=4 months):")
    print(f"  Alpha (ann.): [{_boot['alpha_ann_lo']:+.1%}, {_boot['alpha_ann_hi']:+.1%}]")
    for factor in _reg["factor_columns"]:
        key_lo = f"{factor}_lo"
        key_hi = f"{factor}_hi"
        if key_lo in _boot:
            print(f"  {factor:8s}: [{_boot[key_lo]:+.4f}, {_boot[key_hi]:+.4f}]")

# %% [markdown]
# <a id="placebo-benchmark-random-dollar-neutral-portfolios"></a>
#
# ### 安慰剂基准：随机美元中性组合
#
# 为了区分由信号驱动的因子暴露和由股票池驱动的暴露，下方单元格会从相同股票池中抽取随机美元中性组合，并将策略因子载荷与其分布比较。
#
# 每个随机组合的每条腿持有与选中策略相同数量的股票；该数量从策略规格读取，而非在此写死。持仓数量不同的随机组合，其因子暴露本来就不同；若固定股票数量，在选中集中度变化时，比较对象就不再是策略实际面对的组合。

# %%
_prices_path = CASE_DIR / "labels" / "prices.parquet"
if _prices_path.exists():
    _returns = (
        pl.scan_parquet(_prices_path)
        .select(
            pl.col("timestamp").cast(pl.Date),
            pl.col("symbol").cast(pl.String),
            "ret",
        )
        .filter(
            pl.col("timestamp").is_between(_strategy_rets.index.min(), _strategy_rets.index.max())
        )
        .collect()
    )
    _fc_wide = _returns.pivot(on="symbol", index="timestamp", values="ret").to_pandas()
    _fc_wide = _fc_wide.set_index("timestamp")
    _fc_wide.index = pd.to_datetime(_fc_wide.index)

    _placebo = run_placebo_benchmark(
        _fc_wide,
        _factors,
        n_sims=500,
        top_k=RANK1_TOP_K,
        model="ff5_mom",
        seed=SEED,
        periods_per_year=PERIODS_PER_YEAR,
    )

# %%
if _prices_path.exists():
    if _placebo["n_sims"] > 0:
        print(
            f"Placebo benchmark ({_placebo['n_sims']} random dollar-neutral "
            f"portfolios of {RANK1_TOP_K} names per leg):"
        )
        print(
            f"  Random Mkt-RF: {_placebo['Mkt-RF_mean']:+.3f} "
            f"[{_placebo['Mkt-RF_p5']:+.3f}, {_placebo['Mkt-RF_p95']:+.3f}]"
        )
        print(
            f"  Random SMB:    {_placebo['SMB_mean']:+.3f} "
            f"[{_placebo['SMB_p5']:+.3f}, {_placebo['SMB_p95']:+.3f}]"
        )
        print(
            f"  Random HML:    {_placebo['HML_mean']:+.3f} "
            f"[{_placebo['HML_p5']:+.3f}, {_placebo['HML_p95']:+.3f}]"
        )
        print(
            f"  Random alpha (ann): {_placebo['alpha_ann_mean']:+.1%} "
            f"± {_placebo['alpha_ann_std']:.1%}"
        )
        print(f"  Random R²:     {_placebo['r_squared_mean']:.3f}")
        print()

        for factor in ["Mkt-RF", "SMB", "HML"]:
            strat_beta = _reg["betas"].get(factor, 0)
            p5 = _placebo[f"{factor}_p5"]
            p95 = _placebo[f"{factor}_p95"]
            inside = "within" if p5 <= strat_beta <= p95 else "OUTSIDE"
            print(
                f"  Strategy {factor}: {strat_beta:+.3f} - {inside} random 90% CI "
                f"[{p5:+.3f}, {p95:+.3f}]"
            )
else:
    _placebo = {"n_sims": 0}
    print("Prices parquet not found - placebo benchmark skipped.")

# %% [markdown]
# **第一层 / 第二层结果解读。** 回归的 R-squared 表示共同因子覆盖了月度收益变化的多少；剩下的部分就是模型若确实发现因子之外信息所应取得的残差收益。
#
# 显著载荷本身并不能证明模型选出了有效股票，这正是安慰剂比较的作用。从同一股票池中抽取的五百个随机美元中性组合，也会继承该股票池的因子倾斜；因此，若策略 beta 落在它们的区间**之内**，说明的是股票池本身，而非模型。只有落在区间**之外**的 beta 才能归因于筛选。解读每个系数为发现之前，先将其与安慰剂区间对照。

# %% [markdown]
# <a id="8-strategy-tear-sheet"></a>
#
# ## §8 策略综合报告
#
# 诊断库会直接根据磁盘产物为选中版本链生成综合报告。本案例使用向量化回测器，会输出 `daily_returns.parquet`、`weights.parquet` 和 `spec.json`，但**不输出** `trades.parquet`：源数据集（美国公司特征）直接提供组合收益，没有底层成交记录流。生成独立 HTML 综合报告的桥接层 `BacktestProfile` 需要逐笔成交记录，因此这里按设计不提供综合报告。依照策略分析规范，我们不会合成交易记录。
#
# 综合报告原本会展示的内容已分布在其他章节：
#
# - **收益与权益：**§3 的森林图、§3 的权益对照图，以及 §3 的分时期拆解。
# - **风险面板：**§4 的回撤分析；§4b 的行内收益分布、水下回撤、滚动 Sharpe 和尾部风险。
# - **留出集闭环：**§6 的配对自助法置信区间。
# - **因子归因：**§7 的 FF5+MOM 回归和滚动暴露。
# - **机器学习 / IC 诊断：**§3 森林图汇总了带 HAC 置信区间的预测侧 IC；综合报告通常会包含的、以交易为条件的对齐视图，因缺少成交记录流而无法生成。
#
# 这是对本案例数据形态的说明，而非结果。只提供组合收益的数据集会以综合报告的丰富度换取流程简洁性；上方模块化诊断图表承载了同样的证据。

# %%
backtest_dir = CASE_DIR / "run_log" / "backtest" / TOP_HASH
ho_dir = CASE_DIR / "run_log" / "backtest" / HO_HASH
trades_present = (backtest_dir / "trades.parquet").exists()
ho_trades_present = (ho_dir / "trades.parquet").exists()
print(f"Validation backtest_dir: {display_path(backtest_dir)}")
print(f"  trades.parquet present:   {trades_present}")
print(f"  daily_returns.parquet:    {(backtest_dir / 'daily_returns.parquet').exists()}")
print(f"  weights.parquet:          {(backtest_dir / 'weights.parquet').exists()}")
print()
print(f"Holdout backtest_dir:    {display_path(ho_dir)}")
print(f"  trades.parquet present:   {ho_trades_present}")
print()

if trades_present:
    bench_series = bench_val.rename({"benchmark": "ew_return"})["ew_return"].to_numpy()
    meta = BacktestReportMetadata(
        title="US Firm Characteristics - Rank-1 Lineage",
        strategy_name=f"{RANK1_FAMILY}/{RANK1_CONFIG} - {RANK1_LABEL}",
        universe=("~2,500 US firms (filters: min_price=$5, min_ADV=$1M, ex-financials/REITs/ADRs)"),
        benchmark_name="EW universe (validation)",
        evaluation_window=f"{aligned['ts'].min()} to {aligned['ts'].max()}",
        calendar=setup["evaluation"].get("calendar") or "NYSE",
    )
    tear_path = OUTPUT_DIR / f"{CASE_STUDY}_tearsheet.html"
    html = generate_tearsheet_from_run_artifacts(
        backtest_dir,
        template="risk_manager",
        benchmark=bench_series,
        benchmark_name="EW universe (validation)",
        calendar=setup["evaluation"].get("calendar") or "NYSE",
        report_metadata=meta,
        output_path=str(tear_path),
    )
    print(f"Tear sheet written to: {display_path(tear_path)}")
    print(f"HTML size: {len(html):,} bytes")
    tear_status = "rendered"
else:
    tear_status = "skipped_no_trades"

# %% [markdown]
# <a id="9-pre-ch20-judgment--handoff"></a>
#
# ## §9 第 20 章前的判断与交接
#
# 本节是明确交接至第 20 章的位置。下方数值仅涉及 us_firm_characteristics 案例；跨案例比较属于第 20 章的范围。

# %% [markdown]
# 描述策略的每一行都从选中运行自身的回测规格读取，而非在此手动填写，因此表格描述的是当前选中的运行，而不是编写表格时选中的旧运行。

# %% tags=["results"]
_costs = _spec["backtest_config"]
_cost_bps = (_costs["commission"]["rate"] + _costs["slippage"]["rate"]) * 10_000
_execution = _costs["execution"]
op_profile = pl.DataFrame(
    [
        {
            "property": "Selected strategy",
            "value": f"{RANK1_FAMILY}/{RANK1_CONFIG}/{RANK1_LABEL}",
        },
        {
            "property": "Signal",
            "value": f"{_spec['strategy']['signal']['method']}, {RANK1_TOP_K} names per leg",
        },
        {"property": "Allocation", "value": RANK1_ALLOCATOR},
        {"property": "Trading cadence", "value": setup["decision"]["cadence"]},
        {
            "property": "Execution",
            "value": f"{_execution['execution_mode']} at {_execution['execution_price']}",
        },
        {"property": "Registered cost", "value": f"{_cost_bps:.1f} bps per leg"},
        {"property": "Validation Sharpe", "value": f"{val_full['sharpe']:.3f}"},
        {"property": "Holdout Sharpe", "value": f"{ho_full['sharpe']:.3f}"},
        {"property": "Validation max drawdown", "value": f"{val_full['max_drawdown']:.1%}"},
    ]
)
print("Operating profile (us_firm_characteristics, validation window):")
print(op_profile)
print()
print(
    f"Sharpe: {_fmt_ci(val_full['sharpe'], val_full['sharpe_ci95_lo'], val_full['sharpe_ci95_hi'])}"
)
print(f"Info ratio (vs EW val): {_fmt_ci(getattr(metrics, 'information_ratio', None), None, None)}")
print(f"Max drawdown: {val_full['max_drawdown']:.3f}")

# %% tags=["results"]
gate1_status = gate1_validation_sharpe_geq_zero(val_full["sharpe_ci95_lo"])
_gate1_phrase = {
    "pass": "≥ 0 (passes)",
    "fail": "< 0 (fails)",
    "no_data": "CI unavailable",
}[gate1_status]
gate1_evidence = (
    f"Sharpe CI lower bound = {_fmt(val_full['sharpe_ci95_lo'], '.3f')} ({_gate1_phrase})"
)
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
# **本分析未能说明的事项。** 验证窗口使用月度收益与季度更新的公司特征；留出集只有一个日历年——窗口较短，使得 §6 的配对区间跨度可达一个数量级，这是窗口的限制，而非对策略的发现。此处所有数值都针对 setup-primary 标签 `fwd_ret_1m`，它也是等权基准；另两个声明的变体虽已拟合，却从未回测，因此此处的结论不涉及它们。§5 贴近微盘股的成本网格展示了毛收益标题数据未体现的实施摩擦；受到容量限制的部署会使多空价差相对于验证期表现明显缩小。美元中性（多空）策略假设可以按 `setup.yaml` 所列、随时期变化的利率借入空头腿所需股票。§3 报告了家族 cohort 层面的 DSR（raw / MP / ER）变体和 cohort_metrics 中的 PBO 统计，用于校正选择偏差。

# %% [markdown]
# **指向第 20 章。** 本案例为第 20 章 nb01 的选中 Sharpe 与留出集衰减汇总，提供美国股票、月频、公司特征横截面的数据点；§6 的衰减幅度及策略与等权留出集的比较结果，将进入第 20 章 nb05 的衰减分类表；§5 贴近微盘股的成本网格，则为第 20 章 nb04 的成本存活比较提供容量约束案例。
