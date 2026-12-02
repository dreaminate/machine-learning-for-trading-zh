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
# <a id="crypto-perpetuals-what-the-search-actually-found"></a>
#
# # 加密货币永续合约：搜索实际找到了什么
#
# 四个 notebook 逐步缩小了候选范围：[`13_backtest`](13_backtest.ipynb) 对所有预测集进行等权回测，[`14_portfolio_management`](14_portfolio_management.ipynb) 用六种方式调整保留项的仓位，[`15_risk_management`](15_risk_management.ipynb) 尝试了十四种提前退出仓位的方法，[`16_costs`](16_costs.ipynb) 则考察保留配置能够承受多少交易摩擦。本 notebook 会作出本案例研究唯一需要作出的选择，并说明该选择有多大把握。
#
# **后半部分才是关键。**在一个验证期间内对数百次回测排序的筛选漏斗，总会给出一个最高数值。该数值能否作为证据，取决于候选项总数、它自身置信区间的宽度，以及对选择过程进行校正后还剩下多少。只报告选中的那一行而不提供这三项信息，正是本 notebook 要避免的问题。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 跨标签选出一个配置，并说明为什么标签属于配置本身，而不是独立的搜索维度。
# - 将 Sharpe 比率理解为一个区间而非单点，并说明该区间覆盖什么。
# - 应用选择偏差校正，并说明原始数值已经为负时，校正后数值的含义。
# - 区分永续期货策略从价格变动和资金费率中获得的收益。
#
# **书中参考**：第 20 章（策略综合）。
#
# **前置条件**：[`15_risk_management`](15_risk_management.ipynb) 已为每个标签冻结一个覆盖全部三个选择阶段的候选集。
#
# **写入内容**：一个包含整个选择池的候选集。不运行回测、不进行训练，也不评估留出集。

# %%
"""从冻结的验证集候选池中选择并评估一个加密货币永续合约配置。"""

import sqlite3
from contextlib import closing

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

from case_studies.crypto_perps_funding.research_workflow import (
    ALL_LABELS,
)
from case_studies.research import (
    HORIZON_DEPENDENT_PROTOCOL_FIELDS,
    CandidateSet,
    Result,
    candidate_set_supersedes,
    open_study,
)
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from case_studies.utils.uncertainty import (
    annualize_per_period_sharpe_fields,
    compute_backtest_uncertainty,
    compute_cohort_metrics,
    load_daily_returns_with_timestamp,
    periods_per_year_from_setup,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
# 本次运行要替代的 `crypto-final-selection` 代次。其成员是四个最终验证集的并集；当 `15_risk_management` 中应用准入规则的网格不再覆盖登记表中该标签的所有行时，这些集合的成员发生过变化，因此此选择池也会随之变化。该值记录在此处，而非运行时传入：`supersedes` 是代次标识的一部分，因此重跑时若不声明它，计算出的哈希就会与登记行不同，并被拒绝。
# 保持为空，不作更改。登记表已为 stage-04 留出集重建而重置，因此下方每个名称都发布为第一代，没有需要替代的代次。只有重跑改变了既有名称的成员时才需要声明：拒绝信息会打印名称和哈希；应通过共享解析器处理，而不是直接照填，因为读者的干净克隆中没有可供替代的代次。
SUPERSEDES: str = ""

# %%
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)
labels = list(LABELS) if LABELS else list(ALL_LABELS)
# 本次运行自身结果的写入及回读位置：规范运行使用已发布的案例目录，预览运行则使用隔离的预览目录。两个运行档位下 `study.root` 都指向已发布目录，因此预览运行若从中读取，就是在读取他人的登记表。
STORAGE_ROOT = study.storage_root(study.execution_tier)
periods_per_year = periods_per_year_from_setup("crypto_perps_funding")

# %% [markdown]
# <a id="1-one-pool-four-labels"></a>
#
# ## 1. 一个候选池、四个标签
#
# 每个标签都有自己的冻结集合，涵盖基准、仓位配置和风险覆盖阶段。选择的目标是**本案例研究的一个配置**，而非每个标签各选一个，因此四个集合会合并成一个候选池进行比较，所选配置的标签取自对应结果行。
#
# 四个标签不能互换着作为同一实验的输入。`fwd_ret_8h` 和 `fwd_ret_24h` 是不同预测期的连续收益；`fwd_dir_8h` 和 `fwd_dir_8h_3c` 则将 8 小时价格变动分别编码为两类和三类。协议中只有三项会随预测期变化：标签产物、交叉验证划分中的清除间隔，以及特征产物，因为基于模型的特征是按标签拟合的。涵盖四个标签的候选集必须声明这三项是其跨越的比较维度，下方的 `comparable_fields` 就负责声明这一点；`HORIZON_DEPENDENT_PROTOCOL_FIELDS` 是该列表的唯一来源，而非它的副本。其他内容仍必须一致：若成员的 split 或执行档位不同，集合会拒绝它。

# %%
pool_members = []
for label in labels:
    candidates = CandidateSet.one(study, name=f"crypto-final-validation-{label}")
    pool_members.extend(Result.open(study, member) for member in candidates.members)
POOL_NAME = "crypto-final-selection"
pool = CandidateSet.create(
    study,
    POOL_NAME,
    pool_members,
    comparison_contract={"comparable_fields": list(HORIZON_DEPENDENT_PROTOCOL_FIELDS)},
    # 先解析，而非直接传入，原因与 `14` 和 `16` 中记录的一致：声明写在已提交的源码中，而读者的干净克隆里没有可供替代的代次。
    supersedes=candidate_set_supersedes(study, name=POOL_NAME, declared=SUPERSEDES),
)
print(f"{len(pool.members)} candidates across {len(labels)} labels")

# %% [markdown]
# <a id="2-the-selection"></a>
#
# ## 2. 选择结果
#
# 选择池中验证集 Sharpe 最高的配置；整个筛选漏斗在每个阶段都采用这一规则。这里是首次跨标签应用该规则。

# %%
selected = pool.best_validation_sharpe()
catalog = study.backtests.table().filter(pl.col("backtest_hash").is_in(pool.members))
if catalog.height != len(pool.members):
    raise RuntimeError("the backtest catalog does not describe every candidate")

# %% [markdown]
# 所选配置及其来源候选池。stage 列表示该配置来自筛选漏斗的哪个阶段：若来自基准阶段，就说明对该排序而言，仓位配置和风险覆盖都没有优于等权。

# %% tags=["results"]
keyed = catalog.with_columns(
    pl.col("allocation_method").fill_null("equal_weight").alias("allocator"),
    pl.col("risk_method").fill_null("none").alias("overlay"),
)
keyed.filter(pl.col("backtest_hash") == selected.hash).select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "stage",
    "signal_method",
    "allocator",
    "overlay",
    "sharpe",
    "max_drawdown",
    "total_return",
    "num_trades",
)

# %% [markdown]
# 按阶段展示该配置的来源候选池。每个阶段内部的分布范围比任何一行单独数值更有参考价值：它表明候选项之间的差异有多少可能只是偶然造成的。

# %% tags=["results"]
keyed.group_by("stage").agg(
    candidates=pl.len(),
    labels=pl.col("label").n_unique(),
    best_sharpe=pl.col("sharpe").max(),
    median_sharpe=pl.col("sharpe").median(),
    worst_sharpe=pl.col("sharpe").min(),
    above_zero=(pl.col("sharpe") > 0).sum(),
).sort("stage")

# %% [markdown]
# <a id="3-how-much-confidence-the-selection-supports"></a>
#
# ## 3. 该选择有多大把握
#
# 这里有三个不同的问题，答案也各不相同。
#
# **这个数值有多精确？**对所选结果自身的每日收益序列进行平稳区块自助抽样，得到一个百分之九十五的区间；区块长度取自该标签的再平衡步长，使重采样尊重持仓期。该区间描述单条序列的抽样变动，不涉及搜索过程。
#
# **其中有多少来自选择过程？**所选 Sharpe 是整个候选池中的最大值；即使所有尝试都毫无价值，许多次抽样的最大值也会高于真实水平。**折减 Sharpe 比率**会扣除“没有能力”这一零假设下可能得到的最大值。这里计算三个变体：一个原始版本，将每个候选项都视为独立试验；另外两个会对相关候选项作折减——这在此处很重要，因为对二十个预测集进行一百次回测，候选结果绝非彼此独立。
#
# **需要运行多久才能知道？**`min_trl` 表示所选策略需要运行多少期，才能使其 Sharpe 达到常用的百分之五显著性水平。若该数量超过现有数据所能提供的期间数，准确的说法就是验证期间不足以回答这个问题。
#
# 下方会按时间戳对齐候选项并取交集。只有在此前两个阶段都依据**实际交易过的折**而非观测期间数准入候选项时，这种做法才安全：缺席某一折的结果也可能在此完美对齐，却会在不同期间上评分，而筛选漏斗正是要避免这种比较。

# %%
selected_returns = load_daily_returns_with_timestamp("crypto_perps_funding", selected.hash)
if selected_returns is None:
    raise RuntimeError("the selected result has no registered return series")
selected_label = keyed.filter(pl.col("backtest_hash") == selected.hash).item(0, "label")
interval = compute_backtest_uncertainty(
    selected_returns,
    periods_per_year=periods_per_year,
    case_study="crypto_perps_funding",
    label=selected_label,
)

# %%
returns_by_hash = {}
for member in pool.members:
    frame = load_daily_returns_with_timestamp("crypto_perps_funding", member)
    if frame is None:
        raise RuntimeError(f"pool member {member} has no registered return series")
    returns_by_hash[member] = frame
cohort = compute_cohort_metrics(returns_by_hash, periods_per_year=periods_per_year)
if not cohort:
    raise RuntimeError("cohort alignment failed across the selection pool")

# %% [markdown]
# 对齐过程按时间戳取候选池交集；该交集必须完整覆盖最短成员自身的收益序列。若交集更短，就说明成员之间不一致的是*覆盖哪些*日期，而非覆盖多少期；下方校正就会基于它们都未经历过的期间计算。该检查是精确匹配，不设容差。
#
# 即使交集完整，在交集期间上的排名仍可能与登记排名相差一位，因为每个已登记 Sharpe 都是基于各自的收益序列计算，而此处则基于共同期间计算。这是真实差异，因此 notebook 会停止运行，而不会将其与结果并列报告。
#
# 原因在于，`compute_cohort_metrics` 会针对共同期间中排名最高的成员计算 Sharpe、Rademacher 界限和全部三个折减 Sharpe；而下方区间和 PSR 则针对登记的选择结果计算。若二者是同一结果，表格就如其所声称的那样描述一个策略；若不是，表格就会在同一标题下混入两个策略的数值，却没有任何标记说明这一点。

# %%
aligned_periods = int(cohort["n_periods"]) if "n_periods" in cohort else None
shortest = min(frame.height for frame in returns_by_hash.values())
longest = max(frame.height for frame in returns_by_hash.values())
if aligned_periods is not None and aligned_periods < shortest:
    raise RuntimeError(
        f"the pool intersects to {aligned_periods} periods but its shortest member has "
        f"{shortest}, so members cover different dates rather than different amounts"
    )
print(
    f"members span {shortest} to {longest} periods and intersect on "
    f"{aligned_periods if aligned_periods is not None else shortest}"
)
if cohort["leader_hash"] != selected.hash:
    raise RuntimeError(
        f"on the common period the highest Sharpe is {cohort['leader_hash']}, not the "
        f"registered selection {selected.hash}. The cohort statistics below describe the "
        "common-period leader and the interval describes the selection, so publishing them "
        "together would report two strategies as one. Re-select on the aligned period."
    )

# %% [markdown]
# 可以从三个角度解读选中的配置。观测 Sharpe 是该配置实际取得的分数；Rademacher 调整后的 Sharpe 给出对整个搜索同时成立的下界；三行折减 Sharpe 则分别采用不同的候选策略独立性假设，从观测 Sharpe 中扣除 K 个无效候选者里表现最好者的预期 Sharpe。K 按不同收益序列计数，产生完全相同收益序列的配置合计为一次试验。折减值按单期计算，表中将它与预期最大 Sharpe 一起年化，因此各行可以直接比较。

# %% tags=["results"]
annualizer = float(cohort["periods_per_year"]) ** 0.5
statistics = annualize_per_period_sharpe_fields({**interval, **cohort}, cohort["periods_per_year"])
correction_table = pl.DataFrame(
    [
        {
            "metric": name,
            "value": statistics.get(key),
        }
        for name, key in [
            ("candidates (K)", "k_variants"),
            ("selected Sharpe", "leader_sharpe"),
            ("Sharpe, 95% interval low", "sharpe_ci95_lo"),
            ("Sharpe, 95% interval high", "sharpe_ci95_hi"),
            ("probabilistic Sharpe p-value", "psr_pvalue"),
            ("bootstrap block length", "bootstrap_block_length"),
            ("expected max Sharpe under the null, raw K", "expected_max_sharpe_raw"),
            ("deflated Sharpe, raw K", "dsr_raw"),
            ("deflated Sharpe, Marchenko-Pastur K", "dsr_mp"),
            ("deflated Sharpe, effective-rank K", "dsr_er"),
            ("Rademacher-adjusted Sharpe", "ras_leader"),
            ("periods needed for significance, effective-rank K", "min_trl_periods_er"),
        ]
        if key in statistics
    ]
)
with pl.Config(tbl_rows=correction_table.height, fmt_str_lengths=60):
    display(correction_table)

# %% [markdown]
# 下面用文字解读同一组结果。Rademacher 下界从选中配置的 Sharpe 中扣除两部分：候选池 Rademacher 复杂度的两倍，以及两项只取决于候选数量和序列长度的估计误差。指标中已给出复杂度，因此总差距扣除复杂度惩罚后，剩下的就是估计误差项。
#
# 结果的第一句给出验证集 Sharpe，随后列出 bootstrap 区间、概率 Sharpe 检验的 p 值，以及达到显著性所需的期数和实际期数。再往下是同样规模的无效候选池所能达到的预期最大 Sharpe，以及分别按原始候选数、Marchenko–Pastur 估计和有效秩计算的折减 Sharpe。最后一句给出 Rademacher 调整值，并拆开列出复杂度惩罚和基于共同观测期估计的惩罚。

# %% tags=["results"]
data_snooping = 2.0 * statistics["ras_complexity"] * annualizer
estimation = statistics["leader_sharpe"] - statistics["ras_leader"] - data_snooping
common_periods = aligned_periods if aligned_periods is not None else shortest
display(
    Markdown(
        f"The selected configuration posts a validation Sharpe of {statistics['leader_sharpe']:.2f}. "
        f"Its bootstrap interval is [{statistics['sharpe_ci95_lo']:.2f}, "
        f"{statistics['sharpe_ci95_hi']:.2f}], its probabilistic Sharpe p-value is "
        f"{statistics['psr_pvalue']:.3f}, and it needs "
        f"{statistics['min_trl_periods_er']:.0f} periods to reach significance and has "
        f"{common_periods}. The best of {statistics['k_variants']:,} worthless candidates with "
        f"Sharpe ratios this dispersed would be expected to reach "
        f"{statistics['expected_max_sharpe_raw']:.2f}, so the deflated Sharpe is "
        f"{statistics['dsr_raw']:.2f} under the raw count, and {statistics['dsr_mp']:.2f} and "
        f"{statistics['dsr_er']:.2f} under the two shrunk counts. The Rademacher-adjusted Sharpe "
        f"is {statistics['ras_leader']:.2f}: {data_snooping:.2f} for complexity and "
        f"{estimation:.2f} for estimation on {common_periods} observations."
    )
)

# %% [markdown]
# <a id="4-what-the-selected-strategy-did"></a>
#
# ## 4. 所选策略的表现
#
# 展示所选配置在验证折上的累计收益，并与零线对照。资金费率由引擎在每个 8 小时时点、该时点成交前的持仓上结算，因此曲线已经包含资金费率。

# %%
returns = returns_by_hash[selected.hash].sort("timestamp")
column = next(name for name in returns.columns if name != "timestamp")
equity = returns.with_columns(cumulative=(1.0 + pl.col(column)).cum_prod() - 1.0)
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=equity.get_column("timestamp").to_list(),
        y=equity.get_column("cumulative").to_list(),
        mode="lines",
        name="selected configuration",
        line={"color": COLORS["blue"]},
    )
)
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.update_layout(
    title={
        "text": "Cumulative validation return of the selected configuration"
        "<br><sup>Net of the declared cost schedule and of settled funding</sup>",
        "x": 0.02,
        "xanchor": "left",
    },
    xaxis_title="Date",
    yaxis_title="Cumulative return",
    height=480,
    width=1000,
)
show_plotly_with_alt(
    fig,
    "Line chart of the cumulative validation return of the selected configuration over the two "
    "validation folds, with a dashed horizontal line at zero, net of declared costs and settled "
    "funding.",
)

# %% [markdown]
# <a id="where-the-money-came-from"></a>
#
# ### 收益来自哪里
#
# 永续期货策略有两种表现不同的收益来源，而总收益会掩盖策略依赖的是哪一种。价格损益来自合约价格变动；资金费率则是多空双方之间的定期支付，每八小时按照当时持仓结算。若策略收益主要来自资金费率，那么无论它是否以套息策略为目标构建，它实质上都是套息策略；资金费率变号时，其表现也会完全不同。
#
# 各案例研究共用的回测目录只投影它们共有的指标，资金费率不在其中——只有结算资金费率的工具才有该数据。从登记表读取资金费率，可以让此列可用，而无需为了单个案例研究的经济特性扩展所有案例共用的目录。

# %% tags=["results"]
with closing(
    sqlite3.connect(f"file:{STORAGE_ROOT / 'run_log' / 'registry.db'}?mode=ro", uri=True)
) as db:
    funding_row = db.execute(
        "SELECT funding_pnl, funding_events, funding_settlements FROM backtest_metrics "
        "WHERE backtest_hash = ?",
        (selected.hash,),
    ).fetchone()
if funding_row is None:
    raise RuntimeError("the selected result has no registered metrics row")
record = keyed.filter(pl.col("backtest_hash") == selected.hash)
pl.DataFrame(
    [
        {
            "funding_pnl": funding_row[0],
            "funding_events": funding_row[1],
            "funding_settlements": funding_row[2],
            "total_commission": record.item(0, "total_commission"),
            "total_slippage": record.item(0, "total_slippage"),
            "total_return": record.item(0, "total_return"),
        }
    ]
)

# %% [markdown]
# <a id="5-the-holdout-and-what-it-does-to-section-3"></a>
#
# ## 5. 留出集，以及它对第 3 节结论的影响
#
# `config/setup.yaml` 将 2024 年和 2025 年保留为留出集。上文的任何内容都没有在其上拟合、选择或测量：候选池已冻结且不可变，因此查看留出集结果后无法重新选择配置。筛选漏斗的每个阶段，都是为了确保这一点成立。
#
# 测量留出集分三步，且顺序不能颠倒：在训练集和验证集上重新拟合所选配置，预测留出窗口，再使用相同回测规格重放该配置。这由 [`17_holdout_predictions`](17_holdout_predictions.ipynb) 和 [`18_holdout_backtest`](18_holdout_backtest.ipynb) 完成；二者目前都已运行。
#
# 这并不意味着该窗口只能测量一次。规则禁止的是在留出集上作选择，而非重新计算：若发现结果有误，就删除并重新生成。两个 notebook 所防止的是多个代次同时可读，从而避免下游引用自己偏好的数值。

# %% tags=["results"]
holdout_predictions = study.predictions.table().filter(pl.col("split") == "holdout")
# 在将留出集数值与本分析并列之前，必须确认两件不同的事；仅凭阶段标记无法确认其中任何一项。
#
# 第一，带入留出集的配置必须与此处分析的配置相同。第 17、18 个 notebook 通过 `resolve_solvent_carrier` 解析配置，该方法在所有候选结果都覆盖的期间上进行排名；第 2 节则在每个成员各自的期间上为冻结池排名。二者结果一致，第 3 节的群体检查也确保后者没有偏离前者，但这并不意味着两种方法是同一流程。
#
# 第二，登记结果必须是该配置的重放结果。`stage` 只能说明某行由留出集预测集产生，不能说明更多；因此，仅以它作为查询条件，也会返回其他配置器在相同窗口上的运行结果，或已被替代选择留下的结果。解析器会依据策略规格，将留出集回测与所选配置匹配；这一关联才真正建立了沿袭关系，因此下方指标会限定为其返回的哈希。
carrier_lineage = resolve_solvent_carrier("crypto_perps_funding")
if carrier_lineage["val_backtest_hash"] != selected.hash:
    raise RuntimeError(
        f"the holdout was carried by {carrier_lineage['val_backtest_hash']} but this notebook "
        f"analyses {selected.hash}. The sections above and the holdout below would describe "
        "different strategies."
    )
# 本单元下方的说明会陈述留出集结果，因此本单元必须确认确有此结果。查询若静默返回空集，就会在没有报告任何数据的情况下让读者误以为某个数值已通过检查；这比直接拒绝更糟，因为结论仍会照常显示。
holdout_backtest_hash = carrier_lineage["holdout_backtest_hash"]
if holdout_backtest_hash is None:
    raise RuntimeError(
        f"no registered holdout backtest replays {selected.hash}. Run "
        "17_holdout_predictions and 18_holdout_backtest before this notebook; the section "
        "below reports a holdout result and there is none to report."
    )
with closing(
    sqlite3.connect(f"file:{STORAGE_ROOT / 'run_log' / 'registry.db'}?mode=ro", uri=True)
) as db:
    holdout_metrics = db.execute(
        "SELECT m.sharpe, m.cagr, m.max_drawdown, m.n_periods "
        "FROM backtest_metrics m JOIN backtest_runs r ON r.backtest_hash = m.backtest_hash "
        "WHERE r.stage = 'holdout' AND m.backtest_hash = ?",
        (holdout_backtest_hash,),
    ).fetchall()
if len(holdout_metrics) != 1:
    raise RuntimeError(
        f"{len(holdout_metrics)} metrics rows for holdout backtest {holdout_backtest_hash}, "
        "expected exactly one. The window carries one backtest at a time by construction, so "
        "this is a registry that has been written to by something other than 18."
    )
print(
    f"{holdout_predictions.height} holdout prediction set(s) in the registry; "
    f"selection pool {pool.hash} is frozen at {len(pool.members)} members"
)
for sharpe, cagr, max_drawdown, n_periods in holdout_metrics:
    print(
        f"  holdout {holdout_backtest_hash}: Sharpe {sharpe:.3f} over {int(n_periods):,} "
        f"periods, CAGR {cagr:.1%}, max drawdown {max_drawdown:.2%}"
    )

# %% [markdown]
# 在第 3 节中，这个配置的 bootstrap 区间排除了零，概率 Sharpe 检验也拒绝了零假设。但它在留出集上的 Sharpe 为负。该节未经校正的统计量都指向策略有效，折减 Sharpe 却给出了相反判断，留出集的表现与后者一致。
#
# 这只是一次抽样，不能证明折减方法普遍正确。但它确实说明第 3 节中的分歧并非纸上谈兵：如果读者只看到计算正确的区间和 p 值就停止，就会把一个在两年内亏损的策略带入 2024 年。只有校正后的数值提前预示了这一结果。
#
# 这里的教训在于正负号，而非数值大小。两年内在十九个永续合约上出现如此深的回撤，也反映了配置器使用的杠杆，以及除选定的时间退出外没有任何仓位层面止损。因此，留出集结果应被理解为策略优势方向的证据，而不是对该配置实盘收益的精确预测。

# %% [markdown]
# <a id="6-what-to-notice"></a>
#
# ## 6. 观察要点
#
# **逐层筛选缩小了搜索范围，但搜索仍然存在。** 第 2 节的筛选表显示，每一阶段运行的配置都比上一阶段少；候选池仍保留了各阶段运行过的全部配置。第 3 节的校正计入了进行这次搜索的代价。如果只报告最高 Sharpe，就相当于把数千次抽取中的最大值当作一次测量结果来报告。
#
# **未经校正的统计量都支持选中的策略，校正后却得不到同样的结论。** 第 3 节中，选中配置的 bootstrap 区间不包含零，概率 Sharpe 检验拒绝零假设，实际期数也超过达到显著性所需的期数。单看这四个指标，策略似乎有效。但在三种试验次数口径下，折减 Sharpe 都低于零。区间和 p 值针对单条序列，问的是*这一条*收益流是否异于零；折减校正问的是，K 个不同结果中的最好成绩，能否超过 K 个无效策略中最好者可能取得的成绩。这里各候选的 Sharpe 分布很分散，噪声下的预期最大值甚至高于选中配置的 Sharpe。
#
# 因此必须在读取结果前冻结候选池。如果允许分析在读完区间后停止，即使每个支持数字都算对了，也会得到“Sharpe 显著”的报告。
#
# **区间和校正回答的是不同问题。**序列越短，自助抽样区间越宽；候选项越多，折减幅度越大。对单个策略进行长时间回测，会得到较窄区间，且无需作折减。对五百个候选项进行短期回测，则两种问题都会出现；加密货币数据只有两个 8 小时验证折，更接近后一种情况。
#
# Rademacher 调整回答另一个问题：在给定置信水平下，为选中策略的真实 Sharpe 给出一个对所有候选者同时成立的下界。计算时扣除候选池 Rademacher 复杂度的两倍，以及两项估计误差。复杂度衡量表现最好的候选者能在多大程度上拟合符号随机翻转后的标准化收益。估计误差随候选数的对数增大，随序列长度的平方根增大而减小。第 3 节显示，在仅有两年日度观测的情况下，单是估计误差项就超过池中任何策略的 Sharpe，这个下界无法为任何策略提供有效性证据。折减 Sharpe 则根据候选结果自身的离散程度估计噪声最大值，直接回答本阶段关心的选择偏差问题。
#
# **资金费率是一条独立收益流，而非成本项。**上文将它与佣金和滑点并列报告，是因为三者都会降低或提高同一个总收益；但资金费率是其中唯一取决于持仓而非交易的项目，也是唯一可能为正的项目。
#
# **已知局限。**上文所有数据均基于覆盖 2022 和 2023 年的两个验证折、十九个永续合约以及一套已声明的成本费率测量。候选池只包含两个折都交易过的配置，因此此处没有说明选择性交易策略会如何比较——按构造，此类策略无法与这些配置一起排名。第 5 节的留出集只对所选配置进行样本外检验；上文其他所有陈述都基于验证集。
