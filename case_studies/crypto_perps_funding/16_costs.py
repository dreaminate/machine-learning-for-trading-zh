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
# <a id="crypto-perpetuals-how-much-friction-the-surviving-configuration-absorbs"></a>
#
# # 加密货币永续合约：保留配置能够承受多少交易摩擦
#
# 迄今为止，每次回测都采用同一套成本费率，即 `config/setup.yaml` 中声明的费率。本 notebook 完全固定通过整个筛选漏斗的配置——相同模型、相同检查点、相同入场规则、相同配置器、相同风险控制——只改变交易成本。
#
# **本阶段不作任何选择。**此前三个阶段逐步缩小范围：基准阶段遍历所有配置，仓位配置阶段运行排名前十的配置，风险覆盖阶段运行排名第一的配置。成本敏感性分析也只运行排名第一的配置，但它不在候选项之间作选择，而是针对已经选出的配置提出问题；答案是一条曲线，而不是一个排名。下游不会读取此处的排名。
#
# 用曲线呈现结果是合适的，因为单一成本假设只是一个猜测。已声明的费率是曲线上的一个点；若结果只在该点成立，它反映的是猜测是否正确，而不是策略本身。曲线展示的是成本假设在结论发生变化前可以偏移多远。
#
# **学习目标。**完成本 notebook 后，你将能够：
#
# - 将以基点表示的成本水平理解为按成交名义金额收取的费用，并说明为什么将其转化为 Sharpe 变化的是换手率，而非费率本身。
# - 区分随费率变化的逐笔交易执行费用，以及作为持仓属性、不会随费率变化的资金费率现金流。
# - 从成本衰减曲线中读取盈亏平衡点，而非只看一个点估计。
# - 说明为什么统一网格是敏感性分析轴，而不是对已声明费率结构的忠实复现。
#
# **书中参考**：第 18 章（交易成本）。
#
# **前置条件**：[`15_risk_management`](15_risk_management.ipynb) 已为每个标签冻结候选集。
#
# **写入内容**：每个标签和成本水平对应一条 `stage='cost_sensitivity'` 回测记录。不创建候选集，因为本阶段不会从中进行选择。

# %%
"""在加密货币永续合约的保留配置上遍历已声明的成本网格。"""

import sqlite3
from contextlib import closing
from copy import deepcopy
from typing import Any

import plotly.graph_objects as go
import polars as pl

from case_studies.crypto_perps_funding.research_workflow import (
    ALL_LABELS,
    selected_final_result,
)
from case_studies.research import open_study, run_backtests
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.sweep_config import get_cost_grid_bps
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
POPULATION_SUFFIX = "v1"

# %%
study = open_study(
    "crypto_perps_funding", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)
labels = list(LABELS) if LABELS else list(ALL_LABELS)
# 本次运行自身结果的写入及回读位置：规范运行使用已发布的案例目录，预览运行则使用隔离的预览目录。两个运行档位下 `study.root` 都指向已发布目录，因此预览运行若从中读取，就是在读取他人的登记表。
STORAGE_ROOT = study.storage_root(study.execution_tier)
# 规范运行会读取筛选漏斗中冻结的模型集合，并发布自身结果；预览运行只读取和写入自己生成的结果。运行档位决定这一点，工作区则不决定：指定工作区的规范运行只是将整套计算写到其他位置，因此仍读取规范档位的行，并发布到所指向的登记表。过去这里还检查 `WORKSPACE`，导致此类运行被当作自身的预览运行——它看不到自己的第 14 阶段刚写入的规范仓位配置结果，并因“此工作区中没有已交易的预览基准或仓位配置回测……”而停止。
CANONICAL_RUN = EXECUTION_TIER == "canonical"
case_config = get_backtest_config("crypto_perps_funding")

# %% [markdown]
# <a id="1-the-configuration-under-test"></a>
#
# ## 1. 正在检验的配置
#
# **这是本案例研究最终交付的配置，也就是风险管理阶段的胜出项。**筛选漏斗按顺序推进，而本 notebook 是其最后一个阶段，因此值得进行成本敏感性分析的配置，就是通过此前所有阶段——基准、仓位配置和风险覆盖——的那个配置。
#
# 过去此处读取的是仓位配置阶段的胜出项，也就是倒数第二个阶段的结果；只有当风险覆盖没有改善无保护组合时，二者才是同一配置。若风险覆盖带来改善，成本阶梯描述的就会是一个不会交付的配置；而成本行被排除在选择池之外，因此下游也不会对此提出异议。以 `cme_futures` 为例，二者确实不同：覆盖前胜出项的 Sharpe 为 1.209，风险管理后的第 1 名为 1.274。
#
# **没有覆盖规则的配置也可以成为有效的胜出项。**
# [`15_risk_management`](15_risk_management.ipynb) 会将基准、仓位配置结果和风险覆盖结果冻结到每个标签的一个集合中；因此，最佳成员不包含风险规则的标签，表示没有控制规则带来改善，而不是本阶段运行失败。
#
# 通过冻结集合回读，而非重新查询登记表，这一点很重要，因为集合不可变，而查询结果并非如此。登记表会不断增长：之后的运行只要新增一项结果，全新的“最佳结果”查询就会改变返回内容，成本曲线也会因此描述一个不同于上一阶段所选出的配置。`CandidateSet.one` 会将名称解析为唯一标识，否则抛出异常。

# %%
chosen_by_label = {
    label: selected_final_result(study, label=label, canonical=CANONICAL_RUN) for label in labels
}

# %% [markdown]
# 每个标签一行。`stage` 表示保留配置来自此前三个阶段中的哪一个：基准、仓位配置网格或风险覆盖。等权结果仍有资格入选；若它胜出，说明没有任何配置器优于它。若标签的阶段为 `risk_overlay`，则表示有一项控制规则胜出，下方扫描会在保留该规则的情况下计入交易成本。

# %% tags=["results"]
backtests = study.backtests.table(include_preview=not CANONICAL_RUN)
selected = backtests.filter(
    pl.col("backtest_hash").is_in([result.hash for result in chosen_by_label.values()])
).select(
    "label",
    "stage",
    "family",
    "config_name",
    "signal_method",
    pl.col("allocation_method").fill_null("equal_weight").alias("allocator"),
    "sharpe",
    "avg_turnover",
    "prediction_hash",
)
if selected.height != len(chosen_by_label):
    raise RuntimeError("a selected result is absent from the backtest catalog")
selected.sort("label")

# %% [markdown]
# <a id="2-the-grid-and-what-a-level-on-it-means"></a>
#
# ## 2. 网格及其成本水平的含义
#
# `config/setup.yaml` 在 `backtest.sweep.cost_grid_bps` 下声明各个成本水平。每个水平表示按成交名义金额收取的**往返成本，以基点计**，其中一半计为佣金，另一半计为滑点。所有案例研究的成本扫描都采用这种拆分约定，因此本处的曲线可以与其他案例研究的曲线对照。
#
# **该网格是敏感性分析轴，不是已声明的费率结构。**这些合约的实际费率为 4 bp 佣金和 1 bp 滑点额度；本案例研究从交易所的 taker 档费率中取得这组数值。总成本为 5 bps，而网格中也有 5 bps 这一档，但该档将总成本平均拆分，因此摩擦总量相同、分配方式不同，并非重新运行已登记的实际费率点。滑点会改变成交价，佣金则按由此产生的名义金额收取，因此二者并非精确到每一美元都可互换。应将该曲线理解为对统一成本水平的响应。
#
# 网格上限有意设置得高于这些交易场所可能收取的成本。在大型交易所交易永续期货，不会花费 50 bps。运行到这一水平，是为了观察曲线从合理成本区间延伸到不合理区间时，策略是否还有任何利润空间。

# %%
cost_grid = get_cost_grid_bps("crypto_perps_funding")
if not cost_grid:
    raise RuntimeError("crypto_perps_funding declares no backtest.sweep.cost_grid_bps")
declared_total = case_config.commission_bps + case_config.slippage_bps
print(
    f"{len(cost_grid)} declared levels: {', '.join(f'{level:g}' for level in cost_grid)} bps.\n"
    f"Production schedule: {case_config.commission_bps:g} bps commission + "
    f"{case_config.slippage_bps:g} bps slippage = {declared_total:g} bps total"
    + (" (a level on the grid)" if declared_total in cost_grid else " (not a level on the grid)")
)

# %% [markdown]
# <a id="3-running-the-sweep"></a>
#
# ## 3. 运行成本扫描
#
# 对每个标签，都会从已登记的规格中读取该结果自身的策略，并针对每个成本水平重新运行一次。此处不会重建策略中的任何部分：入场规则和配置器都是前两个阶段已经解析出的字段，会从规格中回读而非重新构造，因此配置方式发生变化时，不会悄悄生成另一种策略的成本曲线。
#
# 加载价格时会包含配置器所需的预热期，与仓位配置阶段使用的窗口相同。若基于矩估计的配置器在此处看到的历史更少，它计算出的权重就会不同，而这种差异会被错误归因于成本水平。
#
# 随后会将每个同源结果与其所基于的结果进行核验。核验时只去掉两个成本字段和章节标签，其余字段都必须完全一致。回读策略规格确保扫描本身正确；下方核验则确保错误的扫描无法发布——遗漏一个策略字段不会改变行数，若没有核验，任何人都不会察觉。


# %%
def _non_cost_projection(spec: dict[str, Any]) -> dict[str, Any]:
    """返回成本扫描不应改变的回测规格部分。

    传入 `risk` 才能确保同源结果配置正确；比较投影结果则确保配置有误时无法发布。遗漏一个策略模块仍会让运行成功、登记预期数量的行，并为不同配置定价，因此必须核对规格，而非只核对数量。
    """
    projected = deepcopy(spec)
    projected.pop("chapter", None)
    projected.pop("_runtime_backtest_config", None)
    config = projected.get("backtest_config", {})
    config.pop("commission", None)
    config.pop("slippage", None)
    metadata = config.get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("chapter", None)
        # 这是运行机器上 preset 文件的绝对路径，不属于回测标识的一部分。若保留此字段，检出目录位于其他位置的读者即使策略完全未变，也会无法通过核验。
        metadata.pop("preset_path", None)
    return projected


cost_runs = []
for label in labels:
    chosen = chosen_by_label[label]
    strategy = chosen.spec()["strategy"]
    allocation = strategy.get("allocation")
    # 保留该字段，不得丢弃。风险管理在本阶段之前运行，因此选出的配置可能带有风险覆盖规则；若在重新计价时去掉该控制规则，就会扫描一个不同于上一阶段所选配置的策略，并将差异错误地报告为成本效应。
    risk = strategy.get("risk")
    warmup = strategy_warmup_periods({"allocation": allocation} if allocation else {})
    prices = load_backtest_prices_for(
        "crypto_perps_funding", label, split="validation", warmup_periods=warmup
    )
    predictions = study.predictions.table(include_preview=not CANONICAL_RUN).filter(
        pl.col("prediction_hash") == chosen.spec()["backtest_config"]["metadata"]["prediction_hash"]
    )
    if predictions.height != 1:
        raise RuntimeError(f"{label}: the selected prediction set is not uniquely resolvable")
    for level in cost_grid:
        execution = run_backtests(
            study,
            predictions=predictions,
            signal=strategy["signal"],
            allocation=allocation,
            risk=risk,
            costs={
                "model": "percentage",
                "commission_bps": level / 2,
                "slippage_bps": level / 2,
            },
            prices=prices,
            chapter="ch18",
            population_name=(
                f"crypto-cost-{label}-{level:g}bps-{POPULATION_SUFFIX}" if CANONICAL_RUN else None
            ),
        )
        for result in execution.results:
            if _non_cost_projection(result.spec()) != _non_cost_projection(chosen.spec()):
                raise RuntimeError(
                    f"{label} @ {level:g} bps: a cost sibling changed a non-cost strategy field"
                )
        cost_runs.extend(result.hash for result in execution.results)
        print(
            f"{label} @ {level:g} bps: {len(execution.results)} backtests registered\n"
            f"  this execution: {execution.disclosure()}"
        )

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 从登记表回读结果。`cost_bps` 会从每条已登记规格中还原，而非沿用循环中的值，因此表格描述的是实际运行的内容，而不是原本打算运行的内容。


# %%
def funding_metrics(study_root) -> pl.DataFrame:
    """返回每条已登记回测的资金费率结算数据。

    预测和回测目录只投影各案例研究共用的流水线指标，资金费率不在其中——只有需要结算资金费率的金融工具才有该数据。在此处读取它，可以保留该列，而无需为了一个案例研究的经济特性扩展所有案例共用的目录。
    """
    with closing(
        sqlite3.connect(f"file:{study_root / 'run_log' / 'registry.db'}?mode=ro", uri=True)
    ) as db:
        rows = db.execute(
            "SELECT backtest_hash, funding_pnl, funding_events, funding_settlements "
            "FROM backtest_metrics"
        ).fetchall()
    return pl.DataFrame(
        rows,
        schema=["backtest_hash", "funding_pnl", "funding_events", "funding_settlements"],
        orient="row",
    )


# %%
commission_rate = pl.col("spec_json").str.json_path_match("$.backtest_config.commission.rate")
slippage_rate = pl.col("spec_json").str.json_path_match("$.backtest_config.slippage.rate")
# 按哈希列出结果，而不是回读“这些标签下所有 cost_sensitivity 行”。登记表会保留所有代次，因此若本次运行所选配置发生变化——因为其来源候选集已被替代——旧配置的成本结果仍会留在表中。这样下方的行数检查会在有效重跑时失败；若不作此限制，绘制出的曲线就会混合两个配置。
curve = (
    study.backtests.table(include_preview=not CANONICAL_RUN)
    .filter(pl.col("backtest_hash").is_in(cost_runs))
    .with_columns(
        ((commission_rate.cast(pl.Float64) + slippage_rate.cast(pl.Float64)) * 10_000)
        .round(6)
        .alias("cost_bps")
    )
    .join(funding_metrics(STORAGE_ROOT), on="backtest_hash", how="left")
    .sort("label", "cost_bps")
)
if curve.filter(pl.col("funding_pnl").is_null()).height:
    raise RuntimeError("a registered cost cell has no settled funding recorded")
if curve.filter(~pl.col("complete")).height:
    raise RuntimeError("the cost sweep registered an incomplete result")
expected = len(labels) * len(cost_grid)
if curve.height != expected:
    raise RuntimeError(f"expected {expected} cost cells, the registry holds {curve.height}")

# %% [markdown]
# 每个标签和成本水平一行。`total_commission` 和 `total_slippage` 是引擎实际收取的金额；`funding_pnl` 是同一期间结算的资金费率收益，成本水平不会影响它。

# %% tags=["results"]
curve.select(
    "label",
    "cost_bps",
    "sharpe",
    "total_return",
    "num_trades",
    "avg_turnover",
    "total_commission",
    "total_slippage",
    "funding_pnl",
)

# %% [markdown]
# <a id="the-decay-and-where-it-crosses-zero"></a>
#
# ### 成本衰减及其与零线的交点
#
# 盈亏平衡点是曲线与 Sharpe 零线相交时的成本水平；通过交点两侧的成本水平进行插值求得，而不是取最近的网格点。若某标签的曲线从未穿过零线，就没有盈亏平衡点可报告；这里会明确说明，而不会填入一个值：零成本时已低于零的策略，不会因为成本更低而变得可行；而在 50 bps 时仍高于零的策略，其利润空间超过了网格的测量范围。


# %%
def breakeven_bps(panel: pl.DataFrame) -> float | None:
    """在线性插值的相邻成本水平之间，返回验证集 Sharpe 穿过零线时的成本水平。"""
    rows = panel.sort("cost_bps").select("cost_bps", "sharpe").rows()
    for (low_cost, low_sharpe), (high_cost, high_sharpe) in zip(rows, rows[1:], strict=False):
        if (low_sharpe > 0) != (high_sharpe > 0):
            span = low_sharpe - high_sharpe
            if span == 0:
                return low_cost
            return low_cost + (high_cost - low_cost) * low_sharpe / span
    return None


# %%
breakevens = {label: breakeven_bps(curve.filter(pl.col("label") == label)) for label in labels}
for label in labels:
    panel = curve.filter(pl.col("label") == label).sort("cost_bps")
    crossing = breakevens[label]
    at_zero = panel.item(0, "sharpe")
    if crossing is not None:
        print(f"{label}: Sharpe {at_zero:.2f} at no cost, crossing zero near {crossing:.1f} bps")
    elif at_zero > 0:
        print(
            f"{label}: Sharpe {at_zero:.2f} at no cost, still above zero at {max(cost_grid):g} bps"
        )
    else:
        print(f"{label}: Sharpe {at_zero:.2f} at no cost, below zero across the whole grid")

# %% [markdown]
# 每个标签一条线。竖直标记表示已声明的实际成本总额，水平线表示 Sharpe 为零。若某条线在最左端已经低于水平线，那么该配置的问题并非成本水平。

# %%
fig = go.Figure()
palette = [COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["slate"]]
for index, label in enumerate(labels):
    panel = curve.filter(pl.col("label") == label).sort("cost_bps")
    fig.add_trace(
        go.Scatter(
            x=panel.get_column("cost_bps").to_list(),
            y=panel.get_column("sharpe").to_list(),
            mode="lines+markers",
            name=label,
            line={"color": palette[index % len(palette)]},
        )
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig.add_vline(
    x=declared_total,
    line_width=1,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text=f"declared {declared_total:g} bps",
    annotation_position="top",
)
fig.update_layout(
    title={
        "text": "Validation Sharpe against round-trip cost"
        "<br><sup>One line per label, each holding its surviving configuration fixed</sup>",
        "x": 0.02,
        "xanchor": "left",
    },
    xaxis_title="Round-trip cost on traded notional (bps)",
    yaxis_title="Annualized validation Sharpe",
    height=520,
    width=1000,
)
show_plotly_with_alt(
    fig,
    "Line chart of annualized validation Sharpe against round-trip trading cost in basis points, "
    "one line per label. A dashed horizontal line marks zero Sharpe and a dotted vertical line "
    "marks the declared production cost total. Every line slopes downward as cost rises, and the "
    "spacing between the lines at the left edge is larger than the amount any of them falls "
    "across the whole grid.",
)

# %% [markdown]
# <a id="what-the-cost-level-moves-and-what-it-does-not"></a>
#
# ### 成本水平影响什么、不影响什么
#
# 该组合承担两类费用，上方横轴只表示其中一种。佣金和滑点按笔交易收取，因此会随费率以及组合换手规模变化。资金费率则在每个 8 小时时点对当时持有的仓位结算，因此它是持有仓位而非建立仓位的成本，成本水平完全不会影响它。
#
# 因此，下方资金费率列在整个网格中保持不变，而执行成本列会变化。这也是为什么永续期货上的成本扫描回答的问题比股票组合中的成本扫描更窄：永续期货策略承担的摩擦只有一部分来自交易执行。

# %% tags=["results"]
curve.group_by("label").agg(
    levels=pl.len(),
    sharpe_at_zero=pl.col("sharpe").filter(pl.col("cost_bps") == 0).first(),
    sharpe_at_max=pl.col("sharpe").filter(pl.col("cost_bps") == max(cost_grid)).first(),
    execution_cost_range=(
        (pl.col("total_commission") + pl.col("total_slippage")).max()
        - (pl.col("total_commission") + pl.col("total_slippage")).min()
    ),
    funding_range=pl.col("funding_pnl").max() - pl.col("funding_pnl").min(),
    median_turnover=pl.col("avg_turnover").median(),
).sort("label")

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察要点
#
# **换手率是放大因子。**成本水平是一个费率；只有发生交易时，费率才会产生费用。相同成本水平下，两个配置的 Sharpe 降幅不同，差别在于每次再平衡时它们各自替换了多少仓位。这与上一阶段有关：资金分配越均匀的配置器，组合换手越多；因此，基于某个成本水平下的 Sharpe 作出的仓位配置选择，部分也是在押注该成本水平。
#
# **盈亏平衡点是曲线的属性，而不是某个点的属性。**已声明费率只是读者可能采用的诸多假设之一。只报告该假设下的 Sharpe 就停止，无法说明交易执行略差时结果是否依然成立。已声明成本水平与盈亏平衡点之间的距离就是利润空间；没有利润空间的策略，其已发布结果取决于成本模型必须完全准确。
#
# **资金费率不在这条坐标轴上。**此处每个成本水平都会重新运行相同的资金费率结算，因为资金费率按每个 8 小时时点的持仓收取，与交易费率无关。因此，永续期货策略有两种相互独立的摩擦项，而本 notebook 只改变其中一种。某策略即使能承受执行成本，也仍可能被持仓所支付的资金费率击败。
#
# **已知局限。**网格对所有合约使用统一成本水平，但这些交易场所的实际价差并不统一——主流币种的价差远小于山寨币，因此统一成本会对组合中流动性高的部分过度收费，对其余部分收费不足。扫描改变成本时固定了再平衡频率，而频率也是同一权衡的另一面：交易频率越低，摩擦越少，但对模型信号的反应越慢。此处两者都没有变化，也都不是没有代价的。
#
# **下一步**：[`19_strategy_analysis`](19_strategy_analysis.ipynb) 会作出本案例研究要作出的唯一一次选择，并说明产生该结果的筛选漏斗能提供多大置信度。
