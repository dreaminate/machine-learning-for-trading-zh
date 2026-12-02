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
# <a id="nasdaq-100-microstructure--strategy-analysis"></a>
#
# # NASDAQ-100 微观结构——策略分析
#
# 本笔记本将 NASDAQ-100 微观结构案例研究的回测注册表汇总为一份策略评估报告。每项指标都同时报告区间，而非只报告点估计；
# 策略之间采用配对比较，而不是相减汇总数值；留出集只读取一次。与其他案例研究的比较留给综合分析章节。
#
# 全文贯穿两个概念。**配对比较**：在相同日期评估的两种策略逐日比较，因此共同的市场波动会相互抵消，留下两者之间的差异。
# 若将一个汇总统计量减去另一个，就会丢掉这种配对关系，得到远宽于证据所支持范围的区间。**区块自助法**：通过重采连续日期区块，
# 而非单独日期，来构造区间；因为连续日期的收益彼此相关，若将它们独立重采样，会低估不确定性。
#
# **学习目标**
#
# - 从注册表读取带区间的回测指标，而非抄录点估计
# - 追踪一个入选配置沿流水线各阶段的变化，并将每一阶段的变动归因于该阶段改变的字段
# - 在验证窗口和留出窗口内，分别对照相同日期上的等权基准评估策略
# - 明确设定可失败的门槛，并说明通过门槛能够和不能够证明什么
#
# **书籍对应内容**：第 20 章 §20.1（第 9 节的交接内容会用于第 20 章的跨案例研究汇总）。
#
# **前置要求**：案例研究流水线已运行至 `14_backtest`；注册表已锁定
# （`case_studies/nasdaq100_microstructure/run_log/registry.db`）。
#
# **范围**：不训练模型，也不重新回测。本笔记本读取 `14_backtest` 至 `17_costs` 注册的结果；若结果中没有
# `cohort_metrics` 和 `backtest_paired_metrics`，就会自行从这些运行结果派生，因此本案例不再依赖先运行第 20 章的笔记本。
# 若注册表中已填充这些表，本笔记本不会写入任何内容。

# %%
"""NASDAQ-100 市场微观结构：策略分析。"""

import json
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# ml4t.diagnostic 会加载 cudart；必须先导入 torch，才能优先解析到它捆绑的运行库。
# 此处导入 torch 只为触发该副作用，而 ruff 无法识别这一点——若没有 noqa，清理未使用导入时会删除它，笔记本随后会因加载 cudart 而失败。
import torch  # noqa: F401
import yaml
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.integration import (
    BacktestReportMetadata,
    generate_tearsheet_from_run_artifacts,
)

from case_studies.research import read_only_study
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
)
from case_studies.utils.notebook_contracts import (
    degenerate_prediction_sql,
    derived_tables_off_canonical_universe,
    strategy_input_counts,
)
from case_studies.utils.paired_metrics import populate_paired_metrics, rung_for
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
    plot_concentration_curve,
    plot_equity_drawdown,
    plot_sharpe_waterfall,
    resolve_solvent_carrier,
    write_strategy_assessment,
)
from case_studies.utils.sweep_config import get_universe_filters_for
from case_studies.utils.uncertainty import ENTIRE_REGISTRY, NO_CARRIER
from utils.paths import get_output_dir
from utils.style import show_with_alt

# 所有图形都通过 `show_with_alt` 展示，且均不调用 `tight_layout()`。这两项依据实测，而非风格偏好：`utils/style` 和 `matplotlibrc` 设置了
# `figure.constrained_layout.use`，因此 `tight_layout()` 会发出警告并与已运行的布局引擎冲突；非交互式后端上的 `fig.show()` 则会警告画布无法显示。
# 每幅图都会产生两条 UserWarning，并写入渲染后的单元。本案例中另外六本已处于 `done` 状态的笔记本都采用这一形式，不会调用另外两种方法。
#
# alt 文本描述图表结构、坐标轴和参考线，从不描述哪条序列胜出。排名是注册表中的结果，重建后可能反转；alt 文本则是重建不会重新生成的文字。
# 因此，若在 alt 文本中写入排名，它会悄然过时，而无法看到图表的读者恰恰依赖这一处信息。

# %% tags=["parameters"]
CASE_STUDY = "nasdaq100_microstructure"
MAX_SYMBOLS = 0
# 本笔记本读取的位置。为空时表示规范注册表；冒烟运行则传入上游阶段写入结果时使用的工作区。
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""

# %% [markdown]
# 本笔记本只读取，不注册任何结果；这决定了它打开注册表的方式。所有通过 `open_study` 的路径最终都会调用 `Study.activate()`，
# 该调用会在进程剩余生命周期内改写 `ML4T_OUTPUT_DIR`，并清除以它为键的缓存。因此，之后每次调用
# `get_case_study_dir`，返回的目录都会与此处解析的不同。在没有工作区的规范层级下，该路径会调用 `Study.regenerate`；
# 除非 `features`、`labels` 和 `run_log` 都是符号链接，否则会直接拒绝——维护者工作树中是这种情况，而每个干净克隆中都不是。
#
# `read_only_study` 不会激活 study：它会根据给定的层级和工作区解析根目录，并在其上返回 `Study.at`，
# 使路径工具继续指向该根目录，而不清除变量。`CASE_DIR` 即为该根目录；本笔记本提出的所有问题——目录、配置路径、样本总体和产物——
# 都从该处读取。

# %%
study = read_only_study(
    CASE_STUDY,
    workspace=WORKSPACE or None,
    execution_tier=EXECUTION_TIER,
    entry_point="20_strategy_analysis",
)
CASE_DIR = study.root
PERIODS_PER_YEAR = 252  # 策略收益会先聚合为日频，再计算 Sharpe
OUTPUT_DIR = get_output_dir(20, CASE_STUDY)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)

explorer = BacktestExplorer(CASE_STUDY)
print(explorer)

# %% [markdown]
# <a id="produce-the-derived-tables-this-notebook-reads"></a>
#
# ### 生成本笔记本读取的派生表
#
# 下方会读取 `cohort_metrics` 和 `backtest_paired_metrics`——前者用于折减 Sharpe 与 PBO 列，后者用于查找留出回测对应的验证回测。
# 此前，本案例没有任何位置写入这两张表。本笔记本页首已明确说明：它们“由 `20_strategy_synthesis/01_aggregate_synthesis.py` 填充”，
# 而该脚本属于第 20 章。案例研究若依赖汇总自身结果的上层章节，就无法从自己的流水线独立运行；相应数值也只能等外部程序碰巧运行后才会出现。
#
# 两个生产函数都已存在，并且作用域限定在单个案例研究；它们正是从第 20 章的相应循环中提取的——`populate_paired_metrics` 的 docstring
# 也说明了这一点——而 `cme_futures/17` 笔记本正是这样使用它们。本笔记本沿用相同模式。
#
# 填充操作具有幂等性（按键执行 upsert，精确复现已存数值），但仍会重写注册表，因此只在表缺失或为空时运行。
# 若注册表已经填充，本笔记本就只读，不作任何修改。

# %%
_db = CASE_DIR / "run_log" / "registry.db"
_counts_before = strategy_input_counts(CASE_DIR)
_n_backtests = _counts_before["backtest_runs"]
_n_cohorts = _counts_before["cohort_metrics"]
_n_pairs = _counts_before["backtest_paired_metrics"]

if _n_backtests == 0:
    # 这里应拒绝运行，而不是仅作报告。下方所有图表和门槛都由回测运行结果计算；若没有注册记录，
    # 本笔记本不会给出较弱的答案，而是会生成一份看似完整、实则为空的分析报告。回测记录由 `14_backtest` 填充。
    raise RuntimeError(
        f"{CASE_STUDY} has no registered backtest runs, so there is nothing to analyse. "
        "Run 14_backtest through 17_costs first; this notebook reads what they "
        "register and computes no backtests of its own."
    )

# 两张表都必须使用本案例的规范选择；两者都不传并非同时传入两者的简化版本，而会形成另一套选择。`setup.yaml` 指出，
# 全股票池变体“不是规范排名第一 / 样本组 / DSR 的候选项”，只出现在 `17_costs` 的比较中。因此，若不加筛选就计算样本组，
# 案例声明排除的记录会混入领先结果、试验次数、DSR 和 PBO。筛选条件从 `setup.yaml` 读取，而非在此重写，
# 以免与产生这些回测的网格搜索不一致。配对指标也使用相同的层级限定：nasdaq 的承载配置是成本可行的集成模型，且在留出窗口开放前已确定。
_UNIVERSE_FILTER = get_universe_filters_for(CASE_STUDY)[0]
_RUNG = rung_for(CASE_STUDY)

# 两张表分别填充。若仅用一个“任一表为空”的判断来同时重算两表，而 `compute_and_register` 会以 `replace_all=True` 写入，
# 那么当样本组表正确、配对表为空时，填充配对表会顺带替换掉正确的样本组表。
# 行数只能说明“表是否填充过”，却不能满足重跑时需要的判断。两张表都是按某套选择写入的；若较早运行时使用了不同选择——
# 例如本笔记本还未通过股票池筛选时——表即使完全填充，也可能是错的。两张表都不记录生成它们时使用的选择，
# 因此要根据行所指向的回测来还原：规范记录不能引用规范股票池以外的回测。
_stale = derived_tables_off_canonical_universe(CASE_DIR, _UNIVERSE_FILTER)
for _table in sorted(_stale):
    print(f"{_table} references runs outside {_UNIVERSE_FILTER}, so it is rebuilt")

if _n_cohorts == 0 or "cohort_metrics" in _stale:
    # `compute_and_register` 使用 `replace_all=True` 写入，因此若重建时未算出任何样本组，就会清空整张表，而不是保留旧表；
    # 这与 `populate_paired_metrics` 在相同失败情况下的处理相反。空表也会通过下方的股票池检查，因为检查读取不到任何行；
    # 因此表被清空可能不会被发现，所有样本组图表都会变成空白。在此处、尚能同时获取重建前后行数时捕获这一情况。
    _n_cohorts_before = _n_cohorts
    # 样本组仅按该层级的股票池筛选条件限定，不再应用其他限制：该层级上的每组预测都会计入 K，包括已退役的生成版本。
    _counts = compute_and_register(
        CASE_STUDY, universe_filter=_UNIVERSE_FILTER, prediction_hashes=ENTIRE_REGISTRY
    )
    _n_cohorts = sum(_counts[k] for k in ("family", "stagelabel", "label"))
    if _n_cohorts == 0:
        # 已有注册回测——上方的拒绝逻辑保证了这一点——因此，若运行后没有计算出样本组，说明规范选择未匹配任何记录，
        # 或者每组匹配到的变体过少，无法形成样本组。无论哪种情况，选择偏差图表都没有输入；将它们渲染成空白，
        # 会让读者以为分析后没有发现结果，而非从未计算过。这与本笔记本拒绝空 `backtest_runs` 的理由相同，因此此处也拒绝运行。
        _lost = (
            f" and replaced {_n_cohorts_before} existing rows with none"
            if _n_cohorts_before > 0
            else ""
        )
        raise RuntimeError(
            f"rebuilding cohort_metrics for {_UNIVERSE_FILTER} produced no cohort{_lost}. "
            f"Check that {_UNIVERSE_FILTER} matches the backtest runs this case study "
            f"registered, and that the sweep left more than one variant per cohort."
        )
    print(f"populated cohort_metrics: {_n_cohorts} rows")
else:
    print(f"already populated: cohort_metrics {_n_cohorts} rows")

# 每次运行都会重建配对表；上方的样本组表则只在检查发现异常时重建。股票池筛选无法回答这张表的问题，因为它只读取行所指向的回测。
# 按早期筛选规则写入的配对，可能仍指向当前规范股票池内的回测：2026-09-14，当 `family == "ensemble"` 不再是本案例选中的配置时，
# 排名第一的层级从 Sharpe 为 +0.566 的集成模型变为 `deep_learning/nlinear`（+2.300）；此前写入的集成模型行仍然属于规范记录，
# 仍在成本可行股票池中，标签仍为 `fwd_ret_15m`。该行看起来并不过时，因为“不在当前筛选条件内”和“不再是当前筛选所选”是两回事，
# 而且只有前一种情况能从行本身识别。单看行数无法回答这两者中的任何一个问题。
# 因此这里选择重新计算，而不是验证。`replace_all=True` 会将本次写入作为完整快照；耗时约一秒，而本笔记本总运行约需 25 至 40 秒。
# `NO_CARRIER` 表示生产函数内部按原始 Sharpe 排名，而非解析后的配置路径：本案例固定的层级不属于规范解析器所识别的范围。
_pairs = populate_paired_metrics(
    CASE_STUDY,
    explorer,
    rung=_RUNG,
    replace_all=True,
    carrier=NO_CARRIER,
    prediction_hashes=ENTIRE_REGISTRY,
)
_n_pairs = sum(1 for row in _pairs if "skip" not in row)
print(f"populated backtest_paired_metrics: {_n_pairs} pairs")

# 若重建未能生成规范表，系统会保留旧表；对数据来说这是正确选择——过时表可以重建，删除的行无法恢复——但对本笔记本来说不正确，
# 因为它会继续读取这些行，并呈现基于本章不认可的股票池计算出的选择统计。因此此处应拒绝运行，而不是继续绘图。
# 若注册表尚未填充，就没有非规范股票池的记录可供查找，也不会进入此分支。
_still_stale = derived_tables_off_canonical_universe(CASE_DIR, _UNIVERSE_FILTER)
if _still_stale:
    raise RuntimeError(
        f"{', '.join(sorted(_still_stale))} still reference runs outside "
        f"{_UNIVERSE_FILTER} after rebuilding. The rebuild produced nothing to replace them "
        f"with, so every figure below would describe a selection this case study does not "
        f"make. Re-run the backtests for {_UNIVERSE_FILTER} before this notebook."
    )


def _fmt_ci(point: float | None, lo: float | None, hi: float | None, fmt: str = ".3f") -> str:
    if point is None:
        return "—"
    p = format(point, fmt)
    if lo is None or hi is None:
        return f"{p} [—, —]"
    return f"{p} [{format(lo, fmt)}, {format(hi, fmt)}]"


def _fmt(val: float | None, fmt: str = ".4f") -> str:
    return "—" if val is None else format(val, fmt)


# %% [markdown]
# <a id="1-handoff-from-model-analysis"></a>
#
# ## §1 从模型分析交接而来的配置
#
# 策略阶段只继承一个配置；该配置仅依据验证结果选择一次，候选范围为留出集允许的各阶段——信号、配置和风险覆盖。
#
# 选择由共享解析器 `resolve_solvent_carrier` 完成，而不是在此处按 Sharpe 列排序。同一解析器也供 `18_holdout_predictions` 和
# `19_holdout_backtest` 使用，因此本节报告的正是那两本笔记本重新拟合并计价的配置。若出现以下三种永久性问题，解析器会拒绝，
# 而不是绕过问题继续选择：排名第一的配置没有记录 `max_drawdown`；回撤达到 -100%，其 Sharpe 只是一个已不存在账户上的算术值；
# 或者该配置使用了 `run_backtest` 已不再执行的共形校准版本。
#
# **本案例符合条件的阶段只剩一个。** `UNIVERSE_RESTRICTIONS` 将排名第一的候选限定在 `cost_feasible` 股票池；
# `backtest.sweep.universe_filter` 将其声明为规范股票池，而 `15_portfolio_management` 和 `16_risk_management` 注册的规格都不带 `universe_filter`。
# 因此，配置阶段和风险覆盖阶段在此没有符合条件的记录，所选配置来自基线阶段。
#
# 标签取自实际选择结果，而非预先假定。候选池覆盖所有已声明标签，因此所选策略可能基于变体标签，而不是主要标签；
# 后续所有加载器也都会跟随该选择，而不使用默认值。
#
# **本案例确实如此。** `config/setup.yaml` 将 `fwd_ret_15m` 声明为主要标签，但最终选择了方向变体 `fwd_dir_15m`，
# 因为该标签取得了最高验证 Sharpe。值得明确这一后果，而不是让读者从不同表格中出现的标签自行推断：留出集用在了变体上。
# 阶段网格搜索运行在主要标签上：该标签有全部 60 条配置回测和 20 条风险覆盖回测；方向变体没有这些阶段回测记录，只对应那一条留出回测。
# 因此，下文的配置和风险覆盖证据描述的是一个标签，而 §6 的样本外证据描述另一个标签。二者都按各自生成时使用的配置来读取，
# 彼此不能替代。

# %%
carrier = resolve_solvent_carrier(CASE_STUDY)
TOP_HASH = carrier["val_backtest_hash"]
TOP_PHASH = carrier["val_prediction_hash"]
RANK1_FAMILY = carrier["family"]
RANK1_CONFIG = carrier["config_name"]
RANK1_LABEL = carrier["label"]
PRIMARY_LABEL = RANK1_LABEL

_db = CASE_DIR / "run_log" / "registry.db"
with sqlite3.connect(str(_db)) as _con:
    _row = _con.execute(
        "SELECT ic_mean_daily, ic_ci_lo, ic_ci_hi, ic_t_hac, ic_p_hac, ic_n_days, "
        "ic_hac_lag, ic_pct_positive "
        "FROM prediction_metrics WHERE prediction_hash = ?",
        (TOP_PHASH,),
    ).fetchone()

ic_mean, ic_lo, ic_hi, ic_t, ic_p, ic_ndays, ic_lag, ic_pct = _row

print(f"Rank-1: family={RANK1_FAMILY}, config={RANK1_CONFIG}, label={PRIMARY_LABEL}")
print(f"        prediction_hash={TOP_PHASH}, backtest_hash={TOP_HASH}")
print()
print("Daily-pooled IC (validation):")
print(f"  IC = {_fmt_ci(ic_mean, ic_lo, ic_hi, '.4f')}  (HAC, lag={int(ic_lag)})")
print(f"  t_HAC = {ic_t:.3f}, p_HAC = {ic_p:.3f}")
print(f"  n_days = {int(ic_ndays)}, pct_positive = {ic_pct:.1%}")
print(f"  CI status: {ci_status(ic_lo, ic_hi)}")

# %% [markdown]
# 上方单元报告所选预测集在 `prediction_metrics` 中自身的得分和区间。应读取区间，而不只看点估计：区间说明策略所依据的排序
# 是否能与完全没有排序能力区分开来；这是后续分析成立的前提。
#
# 后续报告的概率 Sharpe 比率会从策略层面而非信号层面提出相关问题：考虑收益分布形状后，策略 Sharpe 是否仍能与零区分开来。
# 偶尔大幅盈利、但多数时候小幅亏损的策略可能呈现出偏高的 Sharpe，而这项校正会对其进行折减。
#
# 本案例未在 `setup.yaml` 中声明策略专属的停止条件，因此 §9 会评估适用于任何策略的两个条件：验证区间下限是否达到零，
# 以及留出集相对基准的比较是否在负向排除零。每项条件都会报告为通过、部分通过或失败。

# %% [markdown]
# <a id="2-search-context-family-comparison-and-lineage-waterfall"></a>
#
# ## §2 搜索背景、模型族比较与配置路径瀑布图
#
# 基线阶段在多个模型族和标签期限下生成了许多验证回测。所选记录只是该搜索的一个结果；即便没有任何配置具备优势，
# 在大量配置中搜索也总会产生一个最高值。
#
# 有两个方面可以帮助理解该结果：它在本模型族结果分布中的位置，可以说明它是明显优于相邻配置，还是来自一组差距很小的结果；
# 它在流水线各阶段的变化，则能说明是哪个阶段改变了它，以及变化幅度相对于该变化的不确定性有多大。

# %%
ctx = explorer.search_context("signal")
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
print("Baseline-stage search context:")
print(search_table)

# %% [markdown]
# 模型族比较读取每条回测已存储的区间，而非重新计算，因此图表可以显示误差条，而不只是点。
#
# 该比较限定在规范股票池上，因为基线阶段包含两种股票池，而且它们在各模型族中的分布并不均匀。
# `backtest.sweep.signal_passes` 只会在全股票池上重新运行 `mechanism_top_n` 个预测；这些预测来自第一轮排名最高的模型族。
# 若将两种股票池合并，某个模型族的中位数就会受到其他模型族没有对应记录的行影响。这里有意合并不同标签：
# 此处要回答的是每个模型族的结果分布是什么样，而本案例的大多数模型族都会针对每个标签训练。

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
            JOIN backtest_runs b      ON bm.backtest_hash = b.backtest_hash
            JOIN prediction_sets p    ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t      ON p.training_hash   = t.training_hash
            WHERE b.stage = 'signal'
              AND p.split = 'validation'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
              AND COALESCE(
                  json_extract(b.spec_json, '$.strategy.signal.universe_filter'), 'full'
              ) = ?
            """,
            (_UNIVERSE_FILTER or "full",),
        ).fetchall(),
        schema=["family", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi"],
        orient="row",
    )
if _famdf.is_empty():
    msg = (
        f"No baseline-stage validation backtests on the {_UNIVERSE_FILTER or 'full'} universe "
        f"for {CASE_STUDY}, so there is no family distribution to plot. The rest of this "
        "notebook reads the same universe, so this is the first place a registry missing it "
        "shows up."
    )
    raise RuntimeError(msg)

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
print("Family-level baseline Sharpe summary:")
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
ax.set_title("Family-level Signal Sharpe — IQR + max")
ax.invert_yaxis()
ax.legend(loc="lower right", frameon=False)
show_with_alt(
    fig,
    "Horizontal chart of validation Sharpe by model family. One row per family, named on "
    "the vertical axis which runs top to bottom. A filled circle marks that family's "
    "median Sharpe with a horizontal bar spanning its interquartile range, and a red "
    "cross marks its single best configuration. A dashed vertical line sits at zero "
    "Sharpe. The gap between a family's median and its cross is the spread the best draw "
    "was taken from.",
)

# %% [markdown]
# **如何解读模型族分布。** 柱形显示各模型族验证结果的分布范围，而非每个模型族一个数值。这是有意如此：网格搜索为每个模型族运行了
# 多种配置，所以某个模型族的最佳结果是样本最大值；无论模型族是否有优势，样本量越大，最大值通常也越高。
#
# 应比较中位数来比较模型族；每个区间的宽度则体现配置之间的差异。若各模型族的区间大量重叠，说明它们产生的结果范围相同，
# 最大值的排序并不能证明某个模型族更好。
#
# 此处使用引擎成本模型，并以相同方式应用于每种配置，因此模型族之间的差异并非来自成本收费不同。
# 同样地，所有记录也都限定在同一个股票池上。

# %% [markdown]
# 此配置路径为该预测在流水线的每个阶段各提供一条回测。每个阶段已存储的区间也会一并读取，以便在考虑各自不确定性的前提下，
# 解读相邻阶段之间的变化。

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

print("Lineage stages present for selected prediction:")
for s, info in lineage.items():
    lo, hi = ci_lo.get(s), ci_hi.get(s)
    print(f"  {s}: hash={info['backtest_hash']}, Sharpe={_fmt_ci(info['sharpe'], lo, hi)}")

missing_stages = [s for s in ("cost_sensitivity", "risk_overlay") if s not in lineage]
if missing_stages:
    print()
    print(f"Stage transitions not run for this prediction: {missing_stages}")

# %%
fig = plot_sharpe_waterfall(lineage, ci_lo=ci_lo, ci_hi=ci_hi)
show_with_alt(
    fig,
    "Waterfall of Sharpe across the selected configuration's locked lineage: signal, then "
    "allocation, then cost, then risk overlay, one bar per stage in that order. Each bar carries "
    "asymmetric error bars for its block-bootstrap 95 percent confidence interval. Those are "
    "marginal intervals on each stage and not a test between stages: whether one stage differs "
    "from the next is the paired difference printed below the figure, which can exclude zero "
    "while two bars overlap.",
)

# %% [markdown]
# 阶段间变化读取自已存储的配对比较，而不在此重新计算。若某阶段注册时使用的是另一组预测，该阶段就不属于此配置路径的转换，
# 因此会报告为未运行，而不会根据未配对数值重建。

# %%
ALLOC_HASH = lineage.get("allocation", {}).get("backtest_hash")
if ALLOC_HASH is not None:
    pair = load_paired_metrics(
        CASE_STUDY,
        challenger_hash=ALLOC_HASH,
        benchmark_kind="signal_leader",
    )
    if not pair.is_empty():
        r = pair.row(0, named=True)
        print("Stage transition: allocation challenger vs signal leader")
        print(
            f"  sharpe_diff = "
            f"{_fmt_ci(r['sharpe_diff'], r['sharpe_diff_ci95_lo'], r['sharpe_diff_ci95_hi'])}"
        )
        print(f"  p_value = {r['p_value']:.3f}")
        print(f"  prob_challenger_wins = {r['prob_challenger_wins']:.3f}")
        print(f"  CI status: {ci_status(r['sharpe_diff_ci95_lo'], r['sharpe_diff_ci95_hi'])}")

# %% [markdown]
# 上方打印的阶段变化实时数值读取自 `backtest_paired_metrics`。在本案例中，各阶段变化幅度都很小——头寸级风险覆盖所产生的阶段变化
# 置信区间均未在正向排除零。信号经济性仍是决定性约束；配置器和风险覆盖的选择只是调节亏损幅度，并未带来经可信度验证的正向变化。

# %%
# `top_k` 是入场方案参数，因此本案例中改变该参数的搜索会注册在 `stage=signal`：承载配置在该阶段有 5、10、20 个持仓数的记录，
# 而 `concentration_curve` 默认查询的 allocation 阶段没有记录。按默认阶段查询会抛错，而不是返回空结果；这正是拒绝逻辑的作用：
# 当注册表中完全没有承载配置对应行时，本单元会打印“无集中度数据”并跳过图表。
conc_df = explorer.concentration_curve(TOP_PHASH, stage="signal")
if not conc_df.is_empty():
    fig = plot_concentration_curve(conc_df)
    show_with_alt(
        fig,
        "Line chart of Sharpe against portfolio concentration. The horizontal axis is the "
        "number of positions held, top_k, and the vertical axis is the Sharpe the selected "
        "prediction achieves at each. The shape rather than any single point is the content: "
        "it shows whether concentrating the book helped or hurt.",
    )
    best_per_k = conc_df.sort("sharpe", descending=True).group_by("top_k").first().sort("top_k")
    print("Concentration sweep: best Sharpe by top_k:")
    print(best_per_k.select("top_k", "allocator", "sharpe", "max_drawdown"))
else:
    print("No concentration data: no top_k sweep registered for this prediction.")

# %% [markdown]
# **如何解读集中度曲线。** 持仓数量在两方面之间权衡。持有少量标的会将资金集中在排序最靠前的信号上，因此排序正确时收益更高、
# 排序错误时损失也更大；并且随着排名变化，每个标的的换手会更频繁。持有较多标的则会同时稀释收益和损失；当持仓数量接近股票池规模时，
# 投资组合会趋近整个股票池，排序也就不再起作用。
#
# 应关注曲线形状，而非最大值。曲线若有明显的内部峰值，说明持仓广度是该策略的一项重要决策。曲线若较平坦，说明排序信号不够强，
# 集中度不会产生明显影响；表面上的最佳持仓数量只是噪声。

# %% [markdown]
# <a id="3-headline-performance-with-uncertainty"></a>
#
# ## §3 带不确定性的核心绩效
#
# 所选规格是基线 Sharpe 最高的验证窗口回测。每项指标都附带 `backtest_metrics` 生成的区块自助法区间；
# 权益曲线叠图展示策略相对于 NASDAQ-100 股票池等权基准的累计走势。

# %%
full = load_backtest_metrics(CASE_STUDY, backtest_hash=TOP_HASH).row(0, named=True)
full = dict(full)  # 转成可原地修改的副本

_db = CASE_DIR / "run_log" / "registry.db"
_cohort_leader_hash = None
_cohort_leader_sharpe = None
_cohort_stage = None
with sqlite3.connect(str(_db)) as _con:
    _stage_for_rank1 = _con.execute(
        "SELECT stage FROM backtest_runs WHERE backtest_hash = ?",
        (TOP_HASH,),
    ).fetchone()[0]
for _try_stage in dict.fromkeys((_stage_for_rank1, "allocation", "signal")):
    with sqlite3.connect(str(_db)) as _con:
        _cohort = _con.execute(
            """
            SELECT dsr_er, dsr_er_pvalue, expected_max_sharpe_er,
                   min_trl_periods_er, dsr_mp, dsr_mp_pvalue,
                   expected_max_sharpe_mp, min_trl_periods_mp,
                   dsr_raw, dsr_raw_pvalue,
                   expected_max_sharpe_raw, min_trl_periods_raw,
                   n_trials_effective_mp, n_trials_effective_er,
                   pbo, pbo_n_combinations, pbo_n_folds,
                   k_variants, leader_hash, leader_sharpe
            FROM cohort_metrics
            WHERE cohort_type='family' AND stage=? AND label=? AND family=?
              AND leader_sharpe IS NOT NULL
            """,
            (_try_stage, RANK1_LABEL, RANK1_FAMILY),
        ).fetchone()
    if _cohort is not None:
        (
            full["dsr_er"],
            full["dsr_er_pvalue"],
            full["expected_max_sharpe_er"],
            full["min_trl_periods_er"],
            full["dsr_mp"],
            full["dsr_mp_pvalue"],
            full["expected_max_sharpe_mp"],
            full["min_trl_periods_mp"],
            full["dsr_raw"],
            full["dsr_raw_pvalue"],
            full["expected_max_sharpe_raw"],
            full["min_trl_periods_raw"],
            full["n_trials_effective_mp"],
            full["n_trials_effective_er"],
            full["pbo"],
            full["pbo_n_combinations"],
            full["pbo_n_folds"],
            full["k_variants"],
            _cohort_leader_hash,
            _cohort_leader_sharpe,
        ) = _cohort
        _cohort_stage = _try_stage
        # 将 DSR_ER 同步到旧版 `dsr` / `dsr_pvalue` / `expected_max_sharpe` 字段，
        # 使仍读取这些键的下游使用方也能获得基于 ER 默认值的结果。
        full["dsr"] = full["dsr_er"]
        full["dsr_pvalue"] = full["dsr_er_pvalue"]
        full["expected_max_sharpe"] = full["expected_max_sharpe_er"]
        full["min_trl_periods"] = full["min_trl_periods_er"]
        break

spec_block = {
    "case_study": CASE_STUDY,
    "family": RANK1_FAMILY,
    "config_name": RANK1_CONFIG,
    "label": RANK1_LABEL,
    "signal_method": lineage["signal"].get("signal_method"),
    "top_k": lineage["signal"].get("top_k"),
    "allocation": lineage.get("allocation", {}).get("allocator"),
    "risk_overlay": lineage.get("risk_overlay", {}).get("risk_name"),
    "rebalance_step_bars": setup["labels"]["rebalance_step"][RANK1_LABEL],
    "cost_assumption": "engine cost model: 5 bps commission + 2 bps slippage at the baseline stage; per_share_plus_spread sensitivity in §5",
    "validation_window_periods": int(full["n_periods"]) if full["n_periods"] is not None else None,
    "num_trades": int(full["num_trades"]) if full["num_trades"] is not None else None,
    "avg_turnover": full["avg_turnover"],
    "bootstrap_block_length": int(full["bootstrap_block_length"])
    if full["bootstrap_block_length"] is not None
    else None,
    "bootstrap_n": int(full["bootstrap_n"]) if full["bootstrap_n"] is not None else None,
}
print("Rank-1 specification (cross-stage selection, validation window):")
for k, v in spec_block.items():
    print(f"  {k}: {v}")

_block = int(full["bootstrap_block_length"])
_rstep = setup["labels"]["rebalance_step"][RANK1_LABEL]
print(
    f"  audit: bootstrap_block_length={_block} day(s); "
    f"rebalance_step={_rstep} bar(s) ({_rstep * 15} minutes)"
)

# 样本组级联审计：当所选配置路径对应阶段缺少样本组记录时，显示 DSR 的数据来源。
if _cohort_stage and _cohort_stage != _stage_for_rank1:
    print(
        f"  cohort cascade: selected stage `{_stage_for_rank1}` has no "
        f"cohort_metrics row (cross-stage timestamp-alignment limit); "
        f"DSR/EMS/MinTRL/PBO sourced from family cohort `{_cohort_stage}/"
        f"{RANK1_LABEL}/{RANK1_FAMILY}` (k={int(full['k_variants'])}, "
        f"leader_hash={_cohort_leader_hash}, leader_sharpe="
        f"{_cohort_leader_sharpe:+.3f}; spine sibling differs by "
        f"{full['sharpe'] - _cohort_leader_sharpe:+.3f})."
    )
elif _cohort_stage:
    print(
        f"  cohort: family cohort `{_cohort_stage}/{RANK1_LABEL}/"
        f"{RANK1_FAMILY}` (k={int(full['k_variants'])}, leader_hash="
        f"{_cohort_leader_hash}); spine sibling differs by "
        f"{full['sharpe'] - _cohort_leader_sharpe:+.3f}."
    )


# %%
def _row(metric: str, point: str, lo: str, hi: str, status: str) -> dict:
    return {"metric": metric, "point": point, "ci95_lo": lo, "ci95_hi": hi, "status": status}


sharpe_status = ci_status(full["sharpe_ci95_lo"], full["sharpe_ci95_hi"])
sortino_status = ci_status(full["sortino_ci95_lo"], full["sortino_ci95_hi"])
ann_status = ci_status(full["ann_return_ci95_lo"], full["ann_return_ci95_hi"])
mdd_status = ci_status(full["max_dd_ci95_lo"], full["max_dd_ci95_hi"])
calmar_status = ci_status(full["calmar_ci95_lo"], full["calmar_ci95_hi"])

headline = pl.DataFrame(
    [
        _row(
            "Sharpe",
            _fmt(full["sharpe"]),
            _fmt(full["sharpe_ci95_lo"]),
            _fmt(full["sharpe_ci95_hi"]),
            sharpe_status,
        ),
        _row(
            "Sortino",
            _fmt(full["sortino"]),
            _fmt(full["sortino_ci95_lo"]),
            _fmt(full["sortino_ci95_hi"]),
            sortino_status,
        ),
        _row(
            "Annualized return",
            _fmt(full["cagr"]),
            _fmt(full["ann_return_ci95_lo"]),
            _fmt(full["ann_return_ci95_hi"]),
            ann_status,
        ),
        _row(
            "Max drawdown",
            _fmt(full["max_drawdown"]),
            _fmt(full["max_dd_ci95_lo"]),
            _fmt(full["max_dd_ci95_hi"]),
            mdd_status,
        ),
        _row(
            "Calmar",
            _fmt(full["calmar"]),
            _fmt(full["calmar_ci95_lo"]),
            _fmt(full["calmar_ci95_hi"]),
            calmar_status,
        ),
        {
            "metric": "PSR p-value (H0: SR≤0)",
            "point": _fmt(full["psr_pvalue"]),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "DSR_ER (selection-adjusted)",
            "point": _fmt(full.get("dsr_er")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "DSR_ER p-value",
            "point": _fmt(full.get("dsr_er_pvalue")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "DSR_MP",
            "point": _fmt(full.get("dsr_mp")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "DSR_MP p-value",
            "point": _fmt(full.get("dsr_mp_pvalue")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "DSR_RAW (naive raw-K)",
            "point": _fmt(full.get("dsr_raw")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "DSR_RAW p-value",
            "point": _fmt(full.get("dsr_raw_pvalue")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": (
                f"Expected max Sharpe (k={int(full['k_variants'])})"
                if full.get("k_variants") is not None
                else "Expected max Sharpe"
            ),
            "point": _fmt(full.get("expected_max_sharpe_er")),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
        {
            "metric": "PBO (CSCV)",
            "point": _fmt(full.get("pbo"), ".3f"),
            "ci95_lo": "—",
            "ci95_hi": "—",
            "status": "n/a",
        },
    ]
)
print("Rank-1 headline metrics with 95% CIs:")
print(headline)

# %% [markdown]
# 表中的 Sharpe、Sortino 和 Calmar 都已年化；三个 DSR 和预期最大 Sharpe 则按注册表中的日频单位显示。将后四项乘以 252 的平方根，再与 Sharpe 行比较。符号和 p 值不受换算影响。

# %%
# 森林图：所选配置路径的指标及其置信区间条和参考线
ew_val = load_benchmark_metrics(CASE_STUDY, PRIMARY_LABEL, period="validation")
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
ax.axvline(
    ew_val["sharpe"],
    color="#43A047",
    linestyle=":",
    linewidth=1.0,
    label=f"EW validation Sharpe ({ew_val['sharpe']:.2f})",
)
_alloc_sharpe = lineage.get("allocation", {}).get("sharpe")
if _alloc_sharpe is not None:
    ax.axvline(
        _alloc_sharpe,
        color="#E53935",
        linestyle=":",
        linewidth=1.0,
        label=f"Allocation selection Sharpe ({_alloc_sharpe:.2f})",
    )
ax.set_yticks(y)
ax.set_yticklabels([m[0] for m in forest_metrics])
ax.invert_yaxis()
ax.set_xlabel("Value")
ax.set_title("Rank-1 Headline Metrics with 95% CIs")
ax.legend(loc="lower right", fontsize=8, frameon=False)
show_with_alt(
    fig,
    "Forest plot of the selected configuration's headline metrics. One row per metric, named on "
    "the vertical axis, with a point estimate and a horizontal bar for its 95 percent confidence "
    "interval, read on a shared horizontal value axis. A dashed vertical line marks zero, and "
    "further vertical reference lines mark the equal-weight validation Sharpe and the "
    "allocation-stage Sharpe. Those two lines are Sharpe values, so only the Sharpe row is "
    "comparable with them; the Sortino, Calmar and annualized-return rows share the axis but "
    "measure different quantities.",
)

# %% [markdown]
# 策略收益按日存储，而基准收益按决策频率存储，因此在对齐之前会先将基准聚合为日频。
# 否则，在不同频率的序列间比较会将完整的一天与其中一部分配对。

# %%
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
    .group_by("ts")
    .agg(((1 + pl.col("ew_return")).product() - 1).alias("benchmark"))
    .sort("ts")
)

aligned = strat_df.join(bench_val, on="ts", how="inner").sort("ts")
print(
    f"Validation overlay window: {aligned['ts'].min()} → {aligned['ts'].max()}, n={aligned.height}"
)

cum_strat = np.cumprod(1 + aligned["strategy"].to_numpy()) - 1
cum_bench = np.cumprod(1 + aligned["benchmark"].to_numpy()) - 1
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.plot(aligned["ts"], cum_strat, color="#1565C0", linewidth=1.2, label="Selected strategy")
ax.plot(aligned["ts"], cum_bench, color="#43A047", linewidth=1.2, label="EW universe")
ax.axhline(0, color="#9E9E9E", linewidth=0.6, linestyle="--")
ax.set_ylabel("Cumulative return")
ax.set_title("Validation-window cumulative return: selected strategy vs EW universe")
ax.legend(loc="best", frameon=False)
show_with_alt(
    fig,
    "Two cumulative return paths over the validation window, plotted against time. One "
    "line is the selected strategy and the other the equal-weight universe, distinguished "
    "in the legend; the vertical axis is cumulative return and a dashed horizontal line "
    "marks zero. The comparison is the point: the strategy's path is only informative "
    "beside the universe it traded in.",
)

# %% [markdown]
# **如何解读选择偏差校正。** 折减 Sharpe 比率估计：若这些配置都没有优势，如此规模的搜索会出现多高的最高结果；
# 随后据此折减观测结果。搜索的配置越多，校正门槛越高。
#
# 该指标使用三个输入：搜索样本组中的变体数量、收益分布形状和记录长度。三者都会打印出来，而非默认假设；
# 尤其是变体数量会决定校正幅度，若数量中静默包含已选配置的重复项，就会夸大校正。
#
# 另一个要看的量是区分当前结果与零所需的业绩记录长度。如果所需记录比已有历史更长，无论点估计是多少，这段窗口都不足以作出判断。

# %% [markdown]
# <a id="4-risk-and-drawdown-analysis"></a>
#
# ## §4 风险与回撤分析
#
# 风险指标将验证窗口的策略收益与验证期等权基准配对比较。回撤面板展示最严重的回撤阶段及其是否恢复；
# 滚动 Sharpe 和滚动 beta 则说明策略表现是否稳定，还是由窗口中的某一段驱动。
#
# 下方的面板值得从形状而非仅从深度来解读：亏损是贯穿整个窗口持续发生，还是集中在某一个阶段；之后是否有所恢复。
# 这只能说明策略何时亏损，面板本身无法识别原因——成本高于策略优势时，仍可能出现盈利交易和部分恢复；即使完全没有成本，也可能持续下跌。
# 因此 §5 会直接改变成本，而不是从这条曲线中推断成本影响。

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
    "Two stacked panels sharing a time axis. The upper panel is the selected strategy's "
    "cumulative return over the window and the lower panel is its drawdown, the distance "
    "below the running maximum at each moment. Reading a date down both panels pairs a "
    "level of return with the loss being carried to hold it.",
)

# %%
# 滚动 Sharpe 与滚动 beta。`aligned` 为日频——策略收益按日存储，基准也按日复利以与之匹配——
# 因此窗口包含 126 个交易日，约为整个 253 日验证窗口的一半。
ROLL_WINDOW = 126
roll = pa.compute_rolling_metrics(windows=[ROLL_WINDOW], metrics=["sharpe", "beta"])

# 这里对结果作摘要，而不直接打印对象。此前曾打印结果成员的类型，这对策略本身没有说明作用；而本节文字承诺会提供这两条序列——
# 若计算结果未呈现给读者，就等同于从未计算。
_roll_rows = []
for _label, _store in (("Rolling Sharpe", roll.sharpe), ("Rolling beta", roll.beta)):
    _series = _store.get(ROLL_WINDOW)
    _valid = _series.drop_nulls() if _series is not None else None
    if _valid is None or _valid.len() == 0:
        _roll_rows.append({"series": _label, "n": 0, "min": "n/a", "median": "n/a", "max": "n/a"})
        continue
    _roll_rows.append(
        {
            "series": _label,
            "n": _valid.len(),
            "min": f"{_valid.min():+.3f}",
            "median": f"{_valid.median():+.3f}",
            "max": f"{_valid.max():+.3f}",
        }
    )
print(f"Rolling metrics over {ROLL_WINDOW} trading days ({aligned.height} days in the window):")
print(pl.DataFrame(_roll_rows))

# 尾部风险指标直接从注册表读取（此前已计算并存储）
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
print(f"Fold Sharpe range: [{fold_df['sharpe'].min():.3f}, {fold_df['sharpe'].max():.3f}]")
print(f"Fold Sharpe std:   {fold_df['sharpe'].std():.3f}")

# %% [markdown]
# **如何解读上方四项输出。** 每项分别回答其他项无法回答的问题；此处不会抄录任何数值，因为本笔记本每次运行都会从注册表重新解析承载配置，
# 写在本单元中的数值只会对应写入当天排名第一的配置。
#
# *逐折 Sharpe* 说明整体结果来自策略本身，还是由某一个数据块驱动。两个折的正负号相同，只是较弱的证据；若正负号不同，则是有力的反证。
# 由于 `evaluation.n_splits: 2`，没有第三个数据块来打破平局，因此两个折结论不一致时，应对整体结果保持怀疑，而非将其平均。
#
# *偏度和峰度* 描述 Sharpe 背后的收益分布。负偏度且峰度较高，是 Sharpe 容易美化的分布形态，因为 Sharpe 只读取前两个矩：
# 多数小幅盈利，夹杂偶尔的大幅亏损。正偏度则代表相反的收益形态，类似于策略为少数大额盈利支付逐笔交易成本。
#
# *尾部比率* 是第 95 百分位数除以第 5 百分位数绝对值，因此比较的是两个尾部从何处开始，而不是这些分位点之外的尾部有多厚。
# 比率接近 1 时，两个边界大小相近。它与偏度回答的问题不同：偏度由超出这两个分位点的极端值驱动，因此同一序列上二者可能方向相反——
# 罕见的大额亏损会使偏度转负，却不改变第 5 百分位数。二者不一致是分布本身的特征，并不表示其中一个指标有误。
#
# *滚动窗口* 将结果定位到时间上：每个点都是截至该时点的 126 个交易日 Sharpe，因此汇总结果报告整个窗口内估计值的变化范围，
# 而非全期的单个数值。应读取最大值与最小值之间的跨度，而非只看正负号。相邻窗口共享 126 天中的 125 天，因此序列按构造具有自相关；
# 大约 253 天的验证窗口只包含约两个互不重叠的窗口。在这种长度下，平稳序列仅因抽样波动也会改变正负号，因此曲线穿越零点并不代表出现某种状态，
# 全期估计值都为正也不能证明表现稳定。滚动 beta 的解读方式相同，限制也相同：每个点都是基于 126 个重叠交易日的估计；
# 即使组合的总体 beta 为零，样本 beta 仍可能非零。
#
# 美元中性和基准 beta 是两种不同属性，而此处只估计其中一种。美元中性取决于权重——多头与空头名义金额之和是否为零——
# 可直接从配置结果读取。Beta 则描述这些头寸与基准如何共同变动；若多头和空头对基准的敏感度不同，组合即使严格美元中性，也可能带有 beta。
# 滚动 beta 是对后一属性的估计；若序列持续波动，应结合不确定性测量风险敞口，而非只读点估计。

# %% [markdown]
# <a id="5-friction-budget--cost-sensitivity"></a>
#
# ## §5 摩擦预算与成本敏感性
#
# 成本敏感性分析决定高频调仓策略的表现，因为每笔交易都会产生成本，而该策略交易频繁。此处读取两种网格：
# 一种是佣金和滑点从零开始逐步增加的**成本网格**；另一种是依据非信号条件平仓的规则所构成的**风险覆盖网格**。
#
# 两种网格回答不同问题。成本网格衡量策略优势耗尽前能够承受多少摩擦成本，说明策略要求的执行质量，而非其在某项假设下取得的利润。
# 风险覆盖网格则衡量：对表现不佳的头寸*减少交易*，所保留的收益是否超过由此增加的交易成本。
# 两种网格独立搜索，且应用风险覆盖时引擎成本设为零，因此每项结果都可归因于网格改变的字段。
#
# **两种网格都不限于所选配置路径，且使用的股票池不同。** 两者都读取其对应阶段中所有标签的记录；下方按预测期限分层正是为此。
# 成本记录来自 `17_costs`，其候选池固定为规范的 `cost_feasible` 股票池；风险覆盖记录来自 `16_risk_management`，
# 该笔记本将风险规则叠加到未携带 `universe_filter` 的配置阶段规格上，因此这些记录属于全股票池。
# 所以，本节中的成本曲线和任一风险覆盖行并非对同一投资组合的两种测量；§5.2 支持的是阈值间的变化趋势，
# 而不是可与 §5.1 数值直接比较的绝对水平。

# %% [markdown]
# <a id="51-cost-sensitivity-stratified-by-label-horizon"></a>
#
# ### §5.1 按标签期限分层的成本敏感性

# %%
with sqlite3.connect(str(_db)) as _con:
    cost_df = pl.DataFrame(
        _con.execute(
            """
            SELECT
                b.spec_json,
                t.family,
                t.config_name,
                t.label,
                bm.sharpe,
                bm.sharpe_ci95_lo,
                bm.sharpe_ci95_hi,
                bm.max_drawdown,
                bm.cagr,
                bm.num_trades,
                bm.avg_turnover
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash  = b.backtest_hash
            JOIN prediction_sets p   ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t     ON p.training_hash   = t.training_hash
            WHERE b.stage = 'cost_sensitivity'
              AND p.split = 'validation'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """
        ).fetchall(),
        schema=[
            "spec_json",
            "family",
            "config_name",
            "label",
            "sharpe",
            "sharpe_ci95_lo",
            "sharpe_ci95_hi",
            "max_drawdown",
            "cagr",
            "num_trades",
            "avg_turnover",
        ],
        orient="row",
    )


def _cost_bps(spec_str: str) -> float:
    """从锁定规格读取每条腿的基点成本。

    `backtest_config.commission.rate` 和 `backtest_config.slippage.rate`
    都是十进制小数；二者之和乘以 10000，即为每条腿的总成本（基点）。
    """
    spec = json.loads(spec_str)
    bc = spec.get("backtest_config", {})
    comm = bc.get("commission", {}) or {}
    slip = bc.get("slippage", {}) or {}
    return float((comm.get("rate", 0) + slip.get("rate", 0)) * 10000)


cost_df = cost_df.with_columns(
    pl.col("spec_json").map_elements(_cost_bps, return_dtype=pl.Float64).alias("cost_bps")
)

# 按（标签、基点成本）聚合：最佳配置 Sharpe 及区间包络
cost_curve_per_label = (
    cost_df.group_by(["label", "cost_bps"])
    .agg(
        n=pl.len(),
        sharpe_max=pl.col("sharpe").max(),
        sharpe_min=pl.col("sharpe").min(),
        sharpe_median=pl.col("sharpe").median(),
        # 对每个（标签、成本）取 Sharpe 最高回测所在行的置信区间下限：
        # 这是核心结果单元的可信区间下界。
        best_ci_lo=pl.col("sharpe_ci95_lo").top_k_by("sharpe", 1).first(),
        best_ci_hi=pl.col("sharpe_ci95_hi").top_k_by("sharpe", 1).first(),
        best_n_trades=pl.col("num_trades").top_k_by("sharpe", 1).first(),
        best_avg_turnover=pl.col("avg_turnover").top_k_by("sharpe", 1).first(),
        best_family=pl.col("family").top_k_by("sharpe", 1).first(),
        best_config=pl.col("config_name").top_k_by("sharpe", 1).first(),
    )
    .sort(["label", "cost_bps"])
)
print("Per-label cost grid (validation, best Sharpe per (label, cost) cell):")
with pl.Config(tbl_rows=33):
    print(
        cost_curve_per_label.select(
            [
                "label",
                "cost_bps",
                "sharpe_max",
                "best_ci_lo",
                "best_ci_hi",
                "sharpe_median",
                "best_n_trades",
                "best_family",
                "best_config",
            ]
        )
    )

# %%
# 按标签绘制成本曲线：每个标签期限一条线
fig, ax = plt.subplots(figsize=(9.5, 4.5))
label_order = ["fwd_ret_5m", "fwd_ret_15m", "fwd_ret_60m"]
label_colors = {
    "fwd_ret_5m": "#C62828",
    "fwd_ret_15m": "#FB8C00",
    "fwd_ret_60m": "#1565C0",
}
for lbl in label_order:
    sub = cost_curve_per_label.filter(pl.col("label") == lbl).sort("cost_bps")
    if sub.is_empty():
        continue
    xs = sub["cost_bps"].to_numpy()
    ax.plot(
        xs,
        sub["sharpe_max"].to_numpy(),
        color=label_colors[lbl],
        linewidth=1.6,
        marker="o",
        markersize=4,
        label=f"{lbl} (best config)",
    )
    ax.fill_between(
        xs,
        sub["best_ci_lo"].to_numpy(),
        sub["best_ci_hi"].to_numpy(),
        color=label_colors[lbl],
        alpha=0.10,
    )

ax.axhline(0, color="#9E9E9E", linewidth=0.8, linestyle="--")
ax.axhline(
    ew_val["sharpe"],
    color="#43A047",
    linewidth=0.9,
    linestyle=":",
    label=f"EW validation Sharpe ({ew_val['sharpe']:.2f})",
)
ax.axvspan(1.0, 3.0, color="#43A047", alpha=0.08, label="large-cap spread (1–3 bps)")
ax.axvspan(3.0, 8.0, color="#FB8C00", alpha=0.08, label="mid-cap spread (3–8 bps)")
ax.axvline(
    5.0, color="#C62828", linewidth=0.8, linestyle=":", label="protocol friction floor (5 bps)"
)
ax.set_xlabel("Per-leg cost (bps)")
ax.set_ylabel("Sharpe (validation, best config per cost level)")
ax.set_title("Cost sensitivity by label horizon — best config per (label, cost)")
ax.legend(loc="best", fontsize=8, frameon=False)
show_with_alt(
    fig,
    "Line chart of validation Sharpe against per-leg cost in basis points, one line per label "
    "horizon, each showing the best configuration at every cost level with a shaded band around "
    "it. A dashed horizontal line marks zero Sharpe. Two shaded vertical spans mark realistic "
    "spreads, roughly 1 to 3 basis points for large caps and 3 to 8 for mid caps, and a dotted "
    "vertical line marks the protocol's 5 basis point friction floor. That floor is a reference "
    "and not what this case study charges: config/setup.yaml bills a per-share commission plus "
    "symbol-specific half-spreads, not a flat rate.",
)

# %% [markdown]
# 零成本下的交易次数说明各标签在未计入成本前对摩擦成本的暴露程度。若某配置的交易次数翻倍，在相同的单笔成本下，
# 它承受的成本拖累也会翻倍；因此，该计数可以预测各标签成本曲线的斜率，而非曲线水平。

# %%
turnover_table = (
    cost_df.filter(pl.col("cost_bps") == 0)
    .group_by("label")
    .agg(
        n_configs=pl.len(),
        max_sharpe=pl.col("sharpe").max(),
        median_sharpe=pl.col("sharpe").median(),
        max_num_trades=pl.col("num_trades").max(),
        min_num_trades=pl.col("num_trades").min(),
        median_avg_turnover=pl.col("avg_turnover").median(),
    )
    .sort("median_avg_turnover", descending=True)
)
print("Trade count and turnover at zero cost by label horizon:")
print(turnover_table)


# %% [markdown]
# 每个标签报告两个盈亏平衡成本。第一个是点估计仍为正时可承受的最高成本；第二个是区间下限仍为正时可承受的最高成本，
# 这是两者中更严格也更有用的标准：它表示策略仍可承受该成本，并且其表现仍能与完全没有策略区分开来。


# %%
def _breakevens(curve: pl.DataFrame) -> dict:
    point_be = curve.filter(pl.col("sharpe_max") > 0)["cost_bps"].max()
    ci_be = curve.filter(pl.col("best_ci_lo") > 0)["cost_bps"].max()
    return {
        "point_estimate_max_bps": point_be,
        "ci_aware_max_bps": ci_be,
    }


print("Breakeven analysis (per-label):")
for lbl in label_order:
    sub = cost_curve_per_label.filter(pl.col("label") == lbl)
    be = _breakevens(sub)
    print(
        f"  {lbl}: point-estimate Sharpe>0 up to {be['point_estimate_max_bps']} bps; "
        f"CI lower bound>0 up to {be['ci_aware_max_bps']} bps"
    )

print()
print("Realistic NQ100 friction (per setup.yaml):")
print(f"  Cost model: {setup['costs'].get('model')}")
print(f"  Per-share commission: ${setup['costs'].get('per_share')}/share")
print(f"  Minimum per trade: ${setup['costs'].get('minimum', 0.0)}")
print(f"  Half-spread source: {setup['costs'].get('asset_spreads_source', 'n/a')}")
print("See Chapter 18 for transaction-cost framework details.")

# %% [markdown]
# **如何解读成本曲面。** 每一行都展示同一标签的配置路径在不同成本水平下的结果。曲面中的两个特征承载主要信息。
#
# 零成本下的数值代表尚未受到摩擦成本影响的策略表现。若该值本身并非正数，任何成本假设都无法挽救它；这一行其余部分描述的只会是亏损策略如何亏损。
#
# 曲线穿越零点处就是盈亏平衡成本：策略要值得运行所需的执行质量。该数值可以与某交易场所、某订单规模的实际执行水平比较，
# 而基于某个假设成本计算出的利润不能这样比较。
#
# 点估计之外还要看区间。若某一行在所有成本水平上的区间都跨越零点，就说明它在整个网格上都未能确定正负号，
# 表面上的盈亏平衡交点并非有效测量。
#
# 不同预测期限能够承受的摩擦成本不同，原因是算术关系，而非模型差异：更长的期限会让每个头寸持有更久，
# 因此同一单笔成本会分摊到更大的预期价格变动上。

# %% [markdown]
# <a id="52-risk-overlay-sensitivity-sweep"></a>
#
# ### §5.2 风险覆盖敏感性搜索
#
# risk_overlay 阶段在基础配置上按标签应用头寸级风险覆盖：**追踪止损**（价格从入场后的高水位回撤达到阈值时退出该头寸）、
# **止损**（未实现亏损超过阈值时退出）以及**定时退出**（经过固定数量的 bar 后平仓）。每项规则都只作用于单个头寸，
# 组合中的其余头寸仍继续交易。
#
# 组合层面的停机规则——最大回撤限额和每日亏损限额——不纳入此处搜索。一旦触发就会永久停止交易，因此触发此类规则的配置会产生截断收益序列，
# 其汇总统计无法与运行完整窗口的配置比较。这些规则属于治理工具，而非搜索参数。
#
# 搜索真正改变的是阈值。阈值越紧，触发越频繁，也就越常为保护付出成本；它还可能在普通波动时触发，而非在原本想捕捉的亏损时触发。
# 阈值越宽，触发越少、成本越低，保护也越弱。可迁移到其他策略的是阈值之间的变化趋势，而非任一单元的数值水平。

# %%
with sqlite3.connect(str(_db)) as _con:
    risk_df = pl.DataFrame(
        _con.execute(
            """
            SELECT
                b.spec_json,
                t.label,
                bm.sharpe,
                bm.sharpe_ci95_lo,
                bm.sharpe_ci95_hi,
                bm.max_drawdown,
                bm.cagr,
                bm.num_trades,
                bm.avg_turnover,
                bm.volatility
            FROM backtest_runs b
            JOIN backtest_metrics bm ON bm.backtest_hash  = b.backtest_hash
            JOIN prediction_sets p   ON b.prediction_hash = p.prediction_hash
            JOIN training_runs t     ON p.training_hash   = t.training_hash
            WHERE b.stage = 'risk_overlay'
              AND p.split = 'validation'
              AND bm.sharpe IS NOT NULL
              AND (bm.num_trades IS NULL OR bm.num_trades > 0)
            """
        ).fetchall(),
        schema=[
            "spec_json",
            "label",
            "sharpe",
            "sharpe_ci95_lo",
            "sharpe_ci95_hi",
            "max_drawdown",
            "cagr",
            "num_trades",
            "avg_turnover",
            "volatility",
        ],
        orient="row",
    )


def _risk_name(spec_str: str) -> str:
    s = json.loads(spec_str).get("strategy", {}) or {}
    r = s.get("risk_overlay", s.get("risk", {})) or {}
    return r.get("name", r.get("type", "-"))


def _risk_family(spec_str: str) -> str:
    """将头寸级风险覆盖按类别分组，以便可视化。"""
    name = _risk_name(spec_str)
    if name.startswith("trailing_"):
        return "trailing_stop"
    if name.startswith("stop_loss"):
        return "stop_loss"
    if name.startswith("time_exit"):
        return "time_exit"
    return "other"


risk_df = risk_df.with_columns(
    pl.col("spec_json").map_elements(_risk_name, return_dtype=pl.String).alias("risk_name"),
    pl.col("spec_json").map_elements(_risk_family, return_dtype=pl.String).alias("risk_family"),
)

# 按标签和风险覆盖类别汇总
risk_summary = (
    risk_df.group_by(["label", "risk_family"])
    .agg(
        n=pl.len(),
        best_sharpe=pl.col("sharpe").max(),
        best_overlay=pl.col("risk_name").top_k_by("sharpe", 1).first(),
        best_ci_lo=pl.col("sharpe_ci95_lo").top_k_by("sharpe", 1).first(),
        best_ci_hi=pl.col("sharpe_ci95_hi").top_k_by("sharpe", 1).first(),
        best_maxdd=pl.col("max_drawdown").top_k_by("sharpe", 1).first(),
        best_n_trades=pl.col("num_trades").top_k_by("sharpe", 1).first(),
        median_sharpe=pl.col("sharpe").median(),
    )
    .sort(["label", "best_sharpe"], descending=[False, True])
)
print("Risk-overlay sensitivity by (label, family):")
with pl.Config(tbl_rows=20, fmt_str_lengths=40):
    print(risk_summary)

# %%
# 每个标签效果最好的三种风险覆盖——核心挽救效果表
top_per_label = (
    risk_df.sort("sharpe", descending=True)
    .group_by("label")
    .head(3)
    .sort(["label", "sharpe"], descending=[False, True])
)
print("Top-3 risk overlays per label horizon:")
with pl.Config(tbl_rows=12, fmt_str_lengths=40):
    print(
        top_per_label.select(
            [
                "label",
                "risk_name",
                "risk_family",
                "sharpe",
                "sharpe_ci95_lo",
                "sharpe_ci95_hi",
                "max_drawdown",
                "num_trades",
                "avg_turnover",
            ]
        )
    )

# %%
# 森林图：每个（标签、类别）下最佳风险覆盖及其置信区间条
families_order = ["trailing_stop", "stop_loss", "time_exit"]
fig, ax = plt.subplots(figsize=(10, 5))
y_pos = []
y_labels = []
y_idx = 0
family_colors = {
    "trailing_stop": "#FB8C00",
    "stop_loss": "#1565C0",
    "time_exit": "#C62828",
}
for lbl in label_order:
    for fam in families_order:
        sub = risk_summary.filter((pl.col("label") == lbl) & (pl.col("risk_family") == fam))
        if sub.is_empty():
            continue
        row = sub.row(0, named=True)
        ax.errorbar(
            row["best_sharpe"],
            y_idx,
            xerr=[
                [row["best_sharpe"] - row["best_ci_lo"]],
                [row["best_ci_hi"] - row["best_sharpe"]],
            ],
            fmt="o",
            color=family_colors.get(fam, "#666"),
            ecolor=family_colors.get(fam, "#666"),
            elinewidth=1.6,
            capsize=4,
            markersize=7,
        )
        y_pos.append(y_idx)
        y_labels.append(f"{lbl} · {fam}\n({row['best_overlay']})")
        y_idx += 1

ax.axvline(0, color="#9E9E9E", linestyle="--", linewidth=0.8)
ax.axvline(
    ew_val["sharpe"],
    color="#43A047",
    linestyle=":",
    linewidth=1.0,
    label=f"EW validation Sharpe ({ew_val['sharpe']:.2f})",
)
ax.set_yticks(y_pos)
ax.set_yticklabels(y_labels, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Validation Sharpe")
ax.set_title("Risk-overlay sensitivity — best overlay per (label, family) with 95% CIs")
ax.legend(loc="lower right", fontsize=8, frameon=False)
show_with_alt(
    fig,
    "Horizontal chart of risk-overlay sensitivity. One row per label and family pair on the "
    "vertical axis, running top to bottom, each showing the best overlay's validation Sharpe as "
    "a point with a horizontal bar for its 95 percent confidence interval. A dashed vertical "
    "line marks zero and a further vertical line marks the reference Sharpe. The intervals are "
    "marginal, one per row, so they place each overlay against those two fixed values and not "
    "against each other.",
)

# %%
# 按标签比较风险覆盖策略与无覆盖基线。
#
# 对整个阶段取 `MAX(sharpe)`，恰好会让恒定预测占优。若预测集在每个折上只给一个数值，就无法排序，
# 组合只会建立一次持仓，之后从不替换：它几乎不产生交易成本，在成本主导的搜索中这是登顶的最便宜路径。
# 下方的 `num_trades > 0` 已考虑过这点，但只排除了零交易次数的情况；此处真正相关的预测集仍会交易一两次。
#
# 这里不另行重写筛选规则：`degenerate_prediction_sql` 与 `resolve_best_backtest_runs` 使用相同条件。
# 第 16、17 章没有这个漏洞，因为它们通过该函数选择；而本单元自行编写了 SQL。
#
# 在本注释针对的注册表中，这只是潜在风险，而非已出现的问题：每个标签的最大值都来自真实模型，交易次数为 900 至 3,165 次；
# 排除恒定预测并未改变任何标签的基线。这里保留该条件，是为了在候选池变化时继续保证这一点，因为下方的 `rescue` 是相对于此基线计算的差值。
no_overlay_baseline = pl.read_database(
    f"""
        SELECT t.label, MAX(bm.sharpe) AS best_signal_sharpe
        FROM backtest_runs b
        JOIN backtest_metrics bm ON bm.backtest_hash  = b.backtest_hash
        JOIN prediction_sets p   ON b.prediction_hash = p.prediction_hash
        JOIN training_runs t     ON p.training_hash   = t.training_hash
        WHERE b.stage = 'signal' AND p.split = 'validation'
          AND bm.sharpe IS NOT NULL AND (bm.num_trades IS NULL OR bm.num_trades > 0)
          {degenerate_prediction_sql("b.prediction_hash")}
        GROUP BY t.label
        """,
    sqlite3.connect(str(_db)),
).filter(pl.col("label").is_in(label_order))

best_overlay_per_label = (
    risk_df.sort("sharpe", descending=True)
    .group_by("label")
    .head(1)
    .select(
        [
            "label",
            "sharpe",
            "sharpe_ci95_lo",
            "sharpe_ci95_hi",
            "risk_name",
            "max_drawdown",
            "num_trades",
        ]
    )
    .rename({"sharpe": "best_overlay_sharpe"})
)
rescue_table = no_overlay_baseline.join(best_overlay_per_label, on="label", how="inner").sort(
    "label"
)
print("Risk-overlay rescue analysis (no-overlay best vs best-overlay):")
print(
    rescue_table.with_columns(rescue=pl.col("best_overlay_sharpe") - pl.col("best_signal_sharpe"))
)

# %% [markdown]
# **如何解读风险覆盖比较。** 每一行都将某标签信号阶段的最佳结果与该标签风险覆盖阶段的最佳结果配对；两者之差就是该配置路径上风险覆盖带来的变化。
#
# 应关注差值，而非数值水平。两侧使用相同信号、配置和成本，唯一差别是退出规则；只有这样，变化才能归因于风险覆盖，而非其所应用的配置。
#
# 风险覆盖会改变头寸平仓的时点。它无法创造信号本身没有的优势；对于亏损配置，它只能改变亏损的方式。
# 将小幅改善解读为挽救策略，正是此配对比较要避免的错误。

# %% [markdown]
# <a id="6-holdout-closure-with-paired-bootstrap"></a>
#
# ## §6 留出集收尾与配对自助法
#
# 留出集上实际部署的模型不一定是验证阶段选中的那个模型。使用留出窗口的训练数据重新训练所选模型，可能会产生退化预测——
# 得分几乎恒定，无法据此排序交易；发生这种情况时，留出集生成器会转而使用下一个已训练模型，而不会回测一个无法产生有效预测的模型。
#
# 因此，留出分析必须以实际部署的模型为准，并将结果与*该模型自身*的验证回测比较。随后进行两项配对检验：将部署模型与其自身验证结果比较，
# 判断表现是否保持；以及将部署模型与留出窗口的等权基准比较，判断它是否优于持有整个股票池。
#
# 两项检验都在共同日期上进行配对比较。若用留出 Sharpe 减去验证 Sharpe，就会丢掉配对关系，所得差值也无法构造可用区间。

# %% [markdown]
# 本案例恰好有一条留出回测。若存在共形加权的同源版本，它只是透明度变体，会因其配置方法而在此排除；
# 因此，下方解析出的唯一结果就是规范读数。
#
# 这里直接解析留出结果，而不要求它与所选预测具有同一配置路径，因为实际部署的模型可能是备用模型。
# 后续配对检验会以实际部署的模型为准，并将其与该模型自身的验证回测进行比较。

# %%
# 上方 Markdown 声明了一个不变量——规范留出回测恰好一条——此处会查询注册表确认，而非直接假定成立。
# `ORDER BY created_at ASC LIMIT 1` 会取最早的记录；若重新运行 `19_holdout_backtest` 后又注册了一条留出回测，
# 新记录就会被静默忽略，本节会依据已被替代的旧结果结束案例研究。注册表只追加不删除，因此此处不能用“最早”作为平局裁决条件。
with sqlite3.connect(str(_db)) as _con:
    _ho_rows = _con.execute(
        """
        SELECT b.backtest_hash, p.training_hash, b.created_at
        FROM backtest_runs b
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        WHERE b.stage IN ('signal','allocation','risk_overlay','holdout')
          AND p.split = 'holdout'
          AND COALESCE(
              json_extract(b.spec_json, '$.strategy.allocation.method'), ''
          ) != 'conformal_weighted'
        ORDER BY b.created_at ASC
        """,
    ).fetchall()
if not _ho_rows:
    msg = (
        f"No canonical holdout backtest registered for {CASE_STUDY}, so §6 has nothing to "
        "close on. `19_holdout_backtest` is what registers it, and it runs after "
        "`18_holdout_predictions` has generated the holdout prediction set."
    )
    raise RuntimeError(msg)
if len(_ho_rows) > 1:
    _listed = ", ".join(f"{h} ({ts})" for h, _, ts in _ho_rows)
    msg = (
        f"{len(_ho_rows)} canonical holdout backtests registered for {CASE_STUDY}: {_listed}. "
        "This section reports one and the registry is append-only, so taking the oldest "
        "would close the case study on a superseded read while the current one sits beside "
        "it. Retire the ones that are not the deployed configuration, or pin the carrier."
    )
    raise RuntimeError(msg)
HO_HASH, _HO_TRAINING, _ = _ho_rows[0]

# 共形加权的同源留出结果（若已注册）——作为透明披露。
# 使用规范留出回测自身的配置路径作为匹配键，而非验证集选择结果。
with sqlite3.connect(str(_db)) as _con:
    _ho_conformal_row = _con.execute(
        """
        SELECT b.backtest_hash, bm.sharpe
        FROM backtest_runs b
        JOIN prediction_sets p ON b.prediction_hash = p.prediction_hash
        JOIN backtest_metrics bm ON bm.backtest_hash = b.backtest_hash
        WHERE b.stage IN ('signal','allocation','risk_overlay','holdout')
          AND p.split = 'holdout'
          AND bm.sharpe IS NOT NULL
          AND json_extract(b.spec_json, '$.strategy.allocation.method') = 'conformal_weighted'
          AND p.training_hash = ?
        ORDER BY b.created_at ASC
        LIMIT 1
        """,
        (_HO_TRAINING,),
    ).fetchone()
HO_HASH_CONFORMAL = _ho_conformal_row[0] if _ho_conformal_row else None
HO_SHARPE_CONFORMAL = _ho_conformal_row[1] if _ho_conformal_row else None

print(f"Validation (selected lineage): {TOP_HASH}")
print(f"Holdout (canonical):           {HO_HASH}")
if HO_HASH_CONFORMAL:
    print(
        f"Holdout (conformal sibling):   {HO_HASH_CONFORMAL} "
        f"(Sharpe {HO_SHARPE_CONFORMAL:+.3f}; transparency variant of "
        "canonical baseline, not used for §6 closure)"
    )

ho_full = load_backtest_metrics(CASE_STUDY, backtest_hash=HO_HASH).row(0, named=True)

with sqlite3.connect(str(_db)) as _con:
    _val_self_row = _con.execute(
        "SELECT benchmark_hash FROM backtest_paired_metrics "
        "WHERE challenger_hash = ? AND benchmark_kind = 'val_rank1_self'",
        (HO_HASH,),
    ).fetchone()
if _val_self_row and _val_self_row[0]:
    val_full = load_backtest_metrics(CASE_STUDY, backtest_hash=_val_self_row[0]).row(0, named=True)
else:
    val_full = full

# %%
# 从 load_paired_metrics 读取的验证集至留出集衰减配对表
val_ho_pair = load_paired_metrics(
    CASE_STUDY,
    challenger_hash=HO_HASH,
    benchmark_kind="val_rank1_self",
)
if val_ho_pair.is_empty():
    print(
        f"[WARN] No val_rank1_self pair registered against holdout {HO_HASH}. "
        "Measured rather than inferred, by calling the producer's own resolution "
        "with this registry: `_val_rank1_carrier` walks the rung-restricted "
        "candidates for one with a matching holdout and finds none, so "
        "`populate_paired_metrics` falls back to the rung leader's prediction "
        "hash as `prefer_prediction_hash`, and `_holdout_lineage_for` pinned on "
        "that hash returns None. Pass the carrier's prediction hash instead and "
        f"the same call resolves {HO_HASH}. What separates them is the label: "
        "the pin is on fwd_ret_15m, where the leader is deep_learning/nlinear at "
        "+2.300, and the carrier that 18 and 19 refit is gbm/default_multiclass "
        "on the fwd_dir_15m variant at +2.416. No fwd_ret_15m candidate has a "
        "holdout, so the walk exhausts. Continuing with NaN val to holdout decay."
    )
    vh = {
        "sharpe_diff": float("nan"),
        "sharpe_diff_ci95_lo": float("nan"),
        "sharpe_diff_ci95_hi": float("nan"),
        "ret_diff": float("nan"),
        "ret_diff_ci95_lo": float("nan"),
        "ret_diff_ci95_hi": float("nan"),
        "max_dd_diff": float("nan"),
        "max_dd_diff_ci95_lo": float("nan"),
        "max_dd_diff_ci95_hi": float("nan"),
        "p_value": float("nan"),
        "prob_challenger_wins": float("nan"),
        "info_ratio": float("nan"),
        "info_ratio_ci95_lo": float("nan"),
        "info_ratio_ci95_hi": float("nan"),
    }
else:
    vh = val_ho_pair.row(0, named=True)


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
        "diff (h−v)": _fmt(diff, ".4f") if diff is not None else "—",
        "diff CI95": f"[{_fmt(lo, '.4f')}, {_fmt(hi, '.4f')}]" if lo is not None else "—",
        "p-value": _fmt(p, ".4f") if p is not None else "—",
    }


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
print("val → holdout paired-bootstrap decay (the selected lineage self):")
print(val_ho_table)
print(f"prob_challenger_wins: {vh['prob_challenger_wins']:.3f}")
print(f"CI status (Sharpe diff): {ci_status(vh['sharpe_diff_ci95_lo'], vh['sharpe_diff_ci95_hi'])}")
print()
print(
    "Note: validation and holdout windows are disjoint (validation 2020-07 "
    "→ 2021-06; holdout 2021-07 → 2021-12), so the populator pairs "
    "the bootstrapped Sharpe series by row index after a min-length "
    "truncation. The CI is interpreted as bootstrap-resampled Sharpe "
    "difference under index-paired draws, not as a calendar-aligned overlap."
)

# %%
# 留出窗口内策略与等权（EW）基准的配对比较
ho_vs_ew = load_paired_metrics(
    CASE_STUDY,
    challenger_hash=HO_HASH,
    benchmark_kind="equal_weight_holdout_side_artifact",
)
if ho_vs_ew.is_empty():
    print(
        "[WARN] No equal_weight_holdout_side_artifact pair registered against "
        f"holdout {HO_HASH}. Same resolution as the decay pair above, and it "
        "fails at the same step. The holdout itself carries 420 trades and 128 "
        "daily returns, so this is an absent comparison rather than an absent "
        "result. Continuing with NaN diffs."
    )
    he = {
        "sharpe_diff": float("nan"),
        "sharpe_diff_ci95_lo": float("nan"),
        "sharpe_diff_ci95_hi": float("nan"),
        "ret_diff": float("nan"),
        "ret_diff_ci95_lo": float("nan"),
        "ret_diff_ci95_hi": float("nan"),
        "max_dd_diff": float("nan"),
        "max_dd_diff_ci95_lo": float("nan"),
        "max_dd_diff_ci95_hi": float("nan"),
        "p_value": float("nan"),
        "prob_challenger_wins": float("nan"),
        "info_ratio": float("nan"),
        "info_ratio_ci95_lo": float("nan"),
        "info_ratio_ci95_hi": float("nan"),
    }
else:
    he = ho_vs_ew.row(0, named=True)

ew_ho = load_benchmark_metrics(CASE_STUDY, PRIMARY_LABEL, period="holdout")
print("Holdout strategy vs holdout EW universe:")
print(f"  strategy Sharpe:  {ho_full['sharpe']:.3f}")
print(f"  EW Sharpe:        {ew_ho['sharpe']:.3f}")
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
# **如何解读这两行配对结果。** 每行都报告差值及其区间；解读结果时应以区间为准。
#
# 第一行将部署模型的留出结果与其自身验证结果比较。若差值区间完全位于零以下，说明表现下降幅度超过重采样可解释的范围。
# 若区间包含零，说明本窗口无法区分二者；短留出期中这种情况很常见，也不构成表现保持不变的证据。
#
# 第二行将策略与同一留出日期上的等权基准比较。这项比较才能回答该策略是否值得运行：策略表现可能较验证期有所衰减，却仍胜过基准；
# 也可能维持原有水平，却仍落后于基准。
#
# 留出集只会在 §1 选定的配置路径上读取一次；若要改用其他配置重新计算任一行，留出集就不再是未见数据。


# %% [markdown]
# <a id="7-benchmark-aware-diagnostics"></a>
#
# ## §7 基准感知诊断
#
# 第一层通过 `PortfolioAnalysis`，以 NASDAQ-100 股票池等权基准为参照，报告通用的 alpha/beta/IR 画像。
# 第二层是股票因子归因（FF5+MOM，并使用 HAC 标准误），适用于本股票类案例研究；对于 NQ100 上的美元中性日内策略，
# 因子归因可以回答：在标准股票风险分解之后，是否仍存在剩余 α。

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
print("Layer 1: the selected lineage vs validation EW NASDAQ-100 universe (PortfolioAnalysis):")
print(attr_df)

# %%
# 安慰剂回归：仅以 EW 为解释变量时得到的剩余 α 和 HAC t 统计量。
import statsmodels.api as sm

X = sm.add_constant(bench_arr)
ols = sm.OLS(strat_arr, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
alpha_daily = ols.params[0]
alpha_t = ols.tvalues[0]
alpha_p = ols.pvalues[0]
beta_ew = ols.params[1]
beta_t = ols.tvalues[1]
print()
print("Placebo regression (HAC, maxlags=5):")
print(f"  α (daily) = {alpha_daily:.6f}, α (annualized) = {alpha_daily * PERIODS_PER_YEAR:.4f}")
print(f"  α t-stat = {alpha_t:.3f}, p = {alpha_p:.3f}")
print(f"  β        = {beta_ew:.3f}, β t-stat = {beta_t:.3f}")
print(f"  CI status (α): {'excludes_zero_strong' if alpha_p < 0.05 else 'straddles_zero'}")

# %% [markdown]
# 策略的多头和空头名义金额相等，因此收益已扣除资金成本；回归使用原始收益，而非超额无风险利率收益。
# 标准误计算也考虑了相邻日期之间的相关性。

# %%
strategy_rets = pd.Series(
    strat_arr,
    index=pd.to_datetime(aligned["ts"].to_list()),
    name="strategy",
)
factor_start = str(strategy_rets.index.min().date())
factor_end = str(strategy_rets.index.max().date())
factor_data = load_factor_data(start=factor_start, end=factor_end)
reg = run_factor_regression(
    strategy_rets, factor_data, model="ff5_mom", hac_lags=5, dollar_neutral=True
)

print()
print("Layer 2: FF5+MOM regression (HAC, dollar-neutral)")
print(f"  Observations:    {reg['n_obs']}")
print(f"  Strategy Sharpe: {reg['strategy_sharpe']:+.3f}")
print(f"  Residual Sharpe: {reg['residual_sharpe']:+.3f}")
print(f"  R²:              {reg['r_squared']:.3f}")
print(
    f"  Alpha (ann.):    {reg['alpha_annualized']:+.4f} "
    f"(t={reg['alpha_t_stat']:+.2f}, p={reg['alpha_p_value']:.3f})"
)
print()
print("Factor betas (significant at p<0.05 marked *):")
for factor, beta in reg["betas"].items():
    sig = "*" if reg["p_values"][factor] < 0.05 else ""
    print(f"  {factor:8s}: {beta:+.4f}  (t={reg['t_stats'][factor]:+.2f}){sig}")

# %%
# α 和因子 beta 的区块自助法置信区间
boot = compute_bootstrap_ci(
    strategy_rets,
    factor_data,
    model="ff5_mom",
    n_boot=1000,
    block_size=20,
    dollar_neutral=True,
    seed=42,
)
if boot.get("n_boot", 0) > 0:
    print(f"Bootstrap CIs (n={boot['n_boot']}, block=20 days):")
    print(f"  Alpha (ann.): [{boot['alpha_ann_lo']:+.4f}, {boot['alpha_ann_hi']:+.4f}]")
    for factor in reg["factor_columns"]:
        lo_key, hi_key = f"{factor}_lo", f"{factor}_hi"
        if lo_key in boot:
            print(f"  {factor:8s}: [{boot[lo_key]:+.4f}, {boot[hi_key]:+.4f}]")

# %%
# 滚动因子暴露（63 日窗口，约三个月）
rolling = compute_rolling_exposures(
    strategy_rets, factor_data, model="ff5_mom", window=63, dollar_neutral=True
)
fig_roll = plot_rolling_exposures(
    rolling, title="NQ100 Strategy: Rolling Factor Exposures (63-day, FF5+MOM)"
)
show_with_alt(
    fig_roll,
    "Grid of line panels, one per series: annualized alpha first, then one "
    "coefficient panel for each factor in the FF5+MOM model. Each panel plots the "
    "63-day rolling value against date with a dashed line at zero; the y-axis is "
    "Alpha on the first panel and Beta on the rest. Unused grid slots are hidden.",
)

# %%
# 归因瀑布图
fig_attr = plot_attribution_waterfall(reg, title="NQ100 Strategy: Factor Attribution")
show_with_alt(
    fig_attr,
    "Bar chart with one bar per factor and a grey Residual bar at the right. The "
    "y-axis is Sharpe Contribution, bars are blue above zero and red below, each "
    "carries its value as a label, and a dashed horizontal line marks the strategy's "
    "own Sharpe with its value in the legend.",
)

attr_summary = format_attribution_summary(reg, boot)

# %% [markdown]
# **如何解读因子归因。** 回归分析会估计策略收益中有多少可由已知股票因子暴露解释，以及控制这些因素后还剩下多少。
#
# 因子载荷可以说明多空构造是否带入了非预期的因子倾斜。若策略原本意图保持中性，却出现较大的因子载荷，
# 就意味着承担了非预期的因子押注，其结果也部分来自该因子。
#
# 截距代表因子无法解释的部分。应结合其区间读取：区块自助法区间比参数法区间更宽，因为它不假设不同日期的误差相互独立；
# 因此应以区块自助法区间为准。若截距区间跨越零，说明因子模型已吸收策略产生的全部结果，没有剩余部分可归因于策略本身。
#
# 仅以基准进行的安慰剂回归是对照组。比较二者可以看出结果有多少依赖于更完整的因子集合，而非仅由市场暴露解释。
#
# **从上方回归输出中读取每项暴露，包括正负号和排名。** `plot_attribution_waterfall` 按
# `beta / sum(|beta|) * (strategy_sharpe - residual_sharpe)` 为各因子分摊贡献，因此图中柱形有两点不同于 beta 本身。
# 分摊比例取决于载荷绝对值，而非 beta 乘以该因子自身的 Sharpe；因此，即使某因子在该窗口没有收益，大载荷仍会对应较高的柱形。
# 若因子解释项为负——也就是剩余 Sharpe 高于策略 Sharpe——乘法会翻转所有柱形，因此图中的正负号和排序都与载荷相反。
# 图表展示的是分解形状，不应引用其中的具体数值。


# %% [markdown]
# <a id="8-strategy-tear-sheet"></a>
#
# ## §8 策略概览报告
#
# 诊断库会直接从磁盘产物生成所选配置路径的完整策略概览报告，并将验证窗口的 NASDAQ-100 等权基准作为对比序列。
# 报告 HTML 写入 `OUTPUT_DIR`，并被 git 忽略——读者需在本地重新生成。

# %%
backtest_dir = CASE_DIR / "run_log" / "backtest" / TOP_HASH
ho_dir = CASE_DIR / "run_log" / "backtest" / HO_HASH
ho_has_trades = (ho_dir / "trades.parquet").exists()
print(f"Validation backtest_dir: {backtest_dir} (trades.parquet present)")
print(f"Holdout backtest_dir:    {ho_dir} (trades.parquet present: {ho_has_trades})")
print(
    "Tear sheet sourced from validation backtest; the strategy-analysis convention "
    "renders tear sheets from the validation lineage."
)

# `generate_tearsheet_from_run_artifacts` 需要一维基准收益序列，而非 DataFrame；此处传入按日聚合的 EW 序列。
bench_series = aligned["benchmark"].to_numpy()

meta = BacktestReportMetadata(
    title="NASDAQ-100 Microstructure — Rank-1 Lineage",
    strategy_name=f"{RANK1_FAMILY}/{RANK1_CONFIG} — {PRIMARY_LABEL}",
    universe=(
        f"{setup['universe']['n_assets']} declared NASDAQ-100 constituents, "
        f"{(setup['decision'].get('cadence_by_label') or {}).get(RANK1_LABEL, setup['decision']['bar_frequency'])} cadence"
    ),
    benchmark_name="NQ100 equal-weight universe (validation window)",
    evaluation_window=f"{aligned['ts'].min()} to {aligned['ts'].max()}",
    calendar=setup["evaluation"]["calendar"],
)

tear_path = OUTPUT_DIR / f"{CASE_STUDY}_tearsheet.html"
html = generate_tearsheet_from_run_artifacts(
    backtest_dir,
    template="risk_manager",
    benchmark=bench_series,
    benchmark_name="EW NQ100 universe (validation)",
    calendar=setup["evaluation"]["calendar"],
    report_metadata=meta,
    output_path=str(tear_path),
)
print(f"Tear sheet written to: {tear_path}")
print(f"HTML size: {len(html):,} bytes")

# %% [markdown]
# <a id="9-pre-ch20-judgment--handoff"></a>
#
# ## §9 第 20 章前的判断与交接
#
# 本节是明确交接至第 20 章的节点。下方数值严格限定在 nasdaq100_microstructure 案例内；
# 跨案例研究比较由第 20 章负责。

# %%
op_profile = compute_operating_profile(lineage, setup)
# `compute_operating_profile` 会读取 `evaluation_protocol.rebalance_frequency`，但此处配置未声明该字段，因此在这里补充调仓频率。
#
# 按标签确定调仓频率，而不是使用 `decision.bar_frequency`。后者是案例研究默认值，但承载配置未必使用主要标签——本案例当前就不是；
# 本次运行实际采用的频率是 `decision.cadence_by_label[label]`，也是传给 `resolve_decision_schedule` 的值。
# 对所有 15 分钟标签，二者相同；对 `fwd_ret_60m` 则不同。若读取默认值，就会把策略调仓频率报告为实际频率的四倍。
CARRIER_CADENCE = (setup["decision"].get("cadence_by_label") or {}).get(
    RANK1_LABEL, setup["decision"]["bar_frequency"]
)
op_profile = op_profile.with_columns(
    pl.when(pl.col("property") == "Trading cadence")
    .then(pl.lit(CARRIER_CADENCE))
    .otherwise(pl.col("value"))
    .alias("value")
)
print("Operating profile (nasdaq100_microstructure, validation window):")
print(op_profile)
print()
print(
    f"Sharpe: {_fmt_ci(val_full['sharpe'], val_full['sharpe_ci95_lo'], val_full['sharpe_ci95_hi'])}"
)
print(f"Info ratio (vs EW val): {_fmt_ci(getattr(metrics, 'information_ratio', None), None, None)}")
print(f"Max drawdown: {val_full['max_drawdown']:.3f}")

# %%
# 停止条件评估（通用门槛，见 §1）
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
# <a id="what-the-two-gates-establish-and-what-they-cannot"></a>
#
# ### 两项门槛能够说明什么，以及不能说明什么
#
# 上述门槛都设定为可能失败的条件。每项都针对现有证据提出一个有明确答案的问题，并依据区间而非点估计作答。
#
# 第一项判断验证结果是否能在有利方向上与零区分开来。若策略区间包含零，就未能证明它在开发所依据的窗口内能够盈利；
# 这是最宽松的门槛，应首先应用。
#
# 第二项判断留出结果是否在不利方向上与基准区分开来。它刻意不与第一项构成镜像。通过并不能证明策略有效，
# 只说明此窗口未能证明策略失败；几个月的留出窗口很短，因此未能拒绝原假设只是一项较弱的结论。
#
# 两项门槛都针对 §1 选定的策略，且留出集只评估一次。若改用其他配置重新运行，留出集就不再是未见数据。
#
# §5 的成本和风险覆盖搜索都针对同一配置路径，每次只改变一个字段，因此其差异可归因于被改变的字段。
# 这些搜索不能确立绝对水平：若所有单元格都落在零点同一侧，说明结论不依赖真实值位于搜索区间的何处；
# 这对稳健性的说明强于对盈利能力的说明。
#
# **本分析未涵盖的内容。** 留出窗口相对于自助法重采的区块长度较短，因此区间宽度既反映区块结构，也反映策略波动性。
# 此处没有施加行业或持仓限制，而该股票池集中于单一行业，因此生产版本会限制这一暴露。
# 注册结果使用固定的每股佣金加上按资产测量的半个价差；搜索采用简化的单轴成本，以便同时解读调仓频率和成本。

# %% [markdown] tags=["results"]
# <a id="the-gates-on-this-run"></a>
#
# ### 本次运行的门槛判定

# %%
print(f"Selected lineage: {RANK1_FAMILY}/{RANK1_CONFIG} on {RANK1_LABEL}")
print(f"  backtest {TOP_HASH}  prediction {TOP_PHASH}")
print(f"[{fmt_gate(gate1_status)}] Validation Sharpe interval lower bound at or above zero")
print(f"    {gate1_evidence}")
print(f"[{fmt_gate(gate2_status)}] Holdout difference from benchmark not negative-excluding")
print(f"    {gate2_evidence}")

# %%
# 策略评估 JSON：在现有 schema 中扩展策略分析笔记本字段。
search_ctx = ctx
assessment = {
    "case_study": CASE_STUDY,
    "primary_label": PRIMARY_LABEL,
    "spine_version": "v1",
    "rank1": {
        "family": RANK1_FAMILY,
        "config_name": RANK1_CONFIG,
        "label": RANK1_LABEL,
        "prediction_hash": TOP_PHASH,
        "validation_backtest_hash": TOP_HASH,
        "validation_backtest_hash_cohort_leader": _cohort_leader_hash,
        "holdout_backtest_hash": HO_HASH,
        "holdout_backtest_hash_conformal_sibling": HO_HASH_CONFORMAL,
        "holdout_sharpe_conformal_sibling": (
            float(HO_SHARPE_CONFORMAL) if HO_SHARPE_CONFORMAL is not None else None
        ),
    },
    "cohort_leader_sibling": (
        {
            "cohort_stage": _cohort_stage,
            "cohort_leader_hash": _cohort_leader_hash,
            "cohort_leader_sharpe": (
                float(_cohort_leader_sharpe) if _cohort_leader_sharpe is not None else None
            ),
            "spine_rank1_sharpe": val_full["sharpe"],
            "divergence_reason": (
                "cross_stage_alignment_library_limit: selected stage cohort row absent; "
                f"cascade resolved to family/{_cohort_stage}/{RANK1_LABEL}/{RANK1_FAMILY}"
                if (_cohort_stage and _cohort_stage != _stage_for_rank1)
                else "rank1_is_cohort_stage_match"
            ),
        }
        if _cohort_leader_hash is not None
        else None
    ),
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
        "architecture": "cohort_metrics",
        "cohort_cascade_stage": _cohort_stage,
        "cohort_cascade_fallback_used": (
            _cohort_stage != _stage_for_rank1 if _cohort_stage else None
        ),
        "cohort_leader_hash": _cohort_leader_hash,
        "cohort_leader_sharpe": (
            float(_cohort_leader_sharpe) if _cohort_leader_sharpe is not None else None
        ),
        "k_variants": int(val_full["k_variants"]) if val_full["k_variants"] is not None else None,
        "n_trials_effective_mp": (
            float(val_full.get("n_trials_effective_mp"))
            if val_full.get("n_trials_effective_mp") is not None
            else None
        ),
        "n_trials_effective_er": (
            float(val_full.get("n_trials_effective_er"))
            if val_full.get("n_trials_effective_er") is not None
            else None
        ),
        "dsr_er": val_full.get("dsr_er"),
        "dsr_er_pvalue": val_full.get("dsr_er_pvalue"),
        "dsr_mp": val_full.get("dsr_mp"),
        "dsr_mp_pvalue": val_full.get("dsr_mp_pvalue"),
        "dsr_raw": val_full.get("dsr_raw"),
        "dsr_raw_pvalue": val_full.get("dsr_raw_pvalue"),
        "expected_max_sharpe_er": val_full.get("expected_max_sharpe_er"),
        "expected_max_sharpe_mp": val_full.get("expected_max_sharpe_mp"),
        "expected_max_sharpe_raw": val_full.get("expected_max_sharpe_raw"),
        "min_trl_periods_er": (
            None
            if val_full.get("min_trl_periods_er") in (None, float("inf"))
            else val_full.get("min_trl_periods_er")
        ),
        "pbo": val_full.get("pbo"),
        "pbo_n_combinations": val_full.get("pbo_n_combinations"),
        "pbo_n_folds": val_full.get("pbo_n_folds"),
    },
    "benchmark_relative": {
        "benchmark_name": "equal_weight_universe",
        "benchmark_validation_sharpe": ew_val["sharpe"],
        "benchmark_holdout_sharpe": ew_ho["sharpe"],
        "alpha_annualized_placebo": float(alpha_daily * PERIODS_PER_YEAR),
        "alpha_t_hac": float(alpha_t),
        "beta_to_ew": float(beta_ew),
        "factor_attribution": {
            "status": "applicable",
            "model": "ff5_mom_hac",
            "n_obs": int(reg["n_obs"]),
            "alpha_annualized": float(reg["alpha_annualized"]),
            "alpha_t_hac": float(reg["alpha_t_stat"]),
            "alpha_p_value": float(reg["alpha_p_value"]),
            "residual_sharpe": float(reg["residual_sharpe"]),
            "r_squared": float(reg["r_squared"]),
            "betas": {f: float(b) for f, b in reg["betas"].items()},
            "classification": attr_summary.get("classification"),
        },
    },
    "holdout_decay": {
        "val_hash": TOP_HASH,
        "holdout_hash": HO_HASH,
        "sharpe_diff": vh["sharpe_diff"],
        "sharpe_diff_ci95_lo": vh["sharpe_diff_ci95_lo"],
        "sharpe_diff_ci95_hi": vh["sharpe_diff_ci95_hi"],
        "sharpe_diff_p_value": vh["p_value"],
        "info_ratio": vh["info_ratio"],
        "decay_classification": ci_status(vh["sharpe_diff_ci95_lo"], vh["sharpe_diff_ci95_hi"]),
        "vs_ew_holdout": {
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
    "cost_sensitivity": {
        "grid_shape": {
            "labels": label_order,
            "n_cost_levels": int(cost_curve_per_label["cost_bps"].n_unique()),
            "configs_per_cell": 3,
            "total_rows": int(cost_df.height),
        },
        "per_label": [
            {
                "label": lbl,
                "best_config_at_zero_cost": {
                    "family": cost_curve_per_label.filter(
                        (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                    ).row(0, named=True)["best_family"],
                    "config_name": cost_curve_per_label.filter(
                        (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                    ).row(0, named=True)["best_config"],
                    "sharpe": float(
                        cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                        ).row(0, named=True)["sharpe_max"]
                    ),
                    "ci_lo": float(
                        cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                        ).row(0, named=True)["best_ci_lo"]
                    ),
                    "ci_hi": float(
                        cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                        ).row(0, named=True)["best_ci_hi"]
                    ),
                    "num_trades": float(
                        cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                        ).row(0, named=True)["best_n_trades"]
                    ),
                    "avg_turnover": float(
                        cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
                        ).row(0, named=True)["best_avg_turnover"]
                    ),
                },
                "breakeven": {
                    "point_estimate_max_bps": (
                        None
                        if cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("sharpe_max") > 0)
                        ).is_empty()
                        else float(
                            cost_curve_per_label.filter(
                                (pl.col("label") == lbl) & (pl.col("sharpe_max") > 0)
                            )["cost_bps"].max()
                        )
                    ),
                    "ci_aware_max_bps": (
                        None
                        if cost_curve_per_label.filter(
                            (pl.col("label") == lbl) & (pl.col("best_ci_lo") > 0)
                        ).is_empty()
                        else float(
                            cost_curve_per_label.filter(
                                (pl.col("label") == lbl) & (pl.col("best_ci_lo") > 0)
                            )["cost_bps"].max()
                        )
                    ),
                },
            }
            for lbl in label_order
            if not cost_curve_per_label.filter(
                (pl.col("label") == lbl) & (pl.col("cost_bps") == 0)
            ).is_empty()
        ],
        "realistic_friction_setup_yaml": dict(setup["costs"]),
    },
    "risk_overlay_sensitivity": {
        "grid_shape": {
            "labels": label_order,
            "n_overlays_per_label": 81,
            "total_rows": int(risk_df.height),
        },
        "best_per_label": [
            {
                "label": row["label"],
                "no_overlay_baseline_sharpe": float(row["best_signal_sharpe"]),
                "best_overlay_name": row["risk_name"],
                "best_overlay_sharpe": float(row["best_overlay_sharpe"]),
                "ci_lo": float(row["sharpe_ci95_lo"]),
                "ci_hi": float(row["sharpe_ci95_hi"]),
                "ci_status": ci_status(row["sharpe_ci95_lo"], row["sharpe_ci95_hi"]),
                "max_drawdown": float(row["max_drawdown"]),
                "num_trades": float(row["num_trades"]),
                "rescue_sharpe_units": float(
                    row["best_overlay_sharpe"] - row["best_signal_sharpe"]
                ),
            }
            for row in rescue_table.to_dicts()
        ],
        "best_overlay_family_per_label": [
            {
                "label": row["label"],
                "risk_family": row["risk_family"],
                "best_overlay": row["best_overlay"],
                "best_sharpe": float(row["best_sharpe"]),
                "ci_lo": float(row["best_ci_lo"]),
                "ci_hi": float(row["best_ci_hi"]),
            }
            for row in risk_summary.to_dicts()
        ],
    },
    "kill_gates": {
        "validation_sharpe_ci_lower_bound_geq_zero": gate_passes(gate1_status),
        "holdout_vs_ew_ci_does_not_exclude_zero_negatively": gate_passes(gate2_status),
    },
    "ch20_handoff": {
        "contributes_to": [
            "Ch20 nb01 — cross-CS the selected lineage Sharpe and holdout-decay aggregation",
            "Ch20 nb04 — cost-survival comparison (cadence × cost grid + overlay rescue)",
            "Ch20 nb05 — regime risk layer (position-level overlays modulate magnitude; do not reverse loss)",
        ],
        "asset_class_label": "long_short_equity_intraday",
        "rebalance_step_bars": setup["labels"]["rebalance_step"][PRIMARY_LABEL],
    },
}
assessment_path = write_strategy_assessment(CASE_STUDY, assessment)
print(f"strategy_assessment.json written to: {assessment_path}")
