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
# <a id="sp-500-options-cost-sensitivity"></a>
#
# # 标普 500 期权：成本敏感性
#
# 卖出平值跨式组合所收权利金占标的价值的比例只有几个百分点，而这些合约的报价买卖价差却占权利金的很大一部分。因此，策略结果与交易者实际支付的报价价差比例相比，受模型本身的影响更小。本 notebook 在声明的每个价差比例以及两个期权股票池上，针对每个模型家族重新运行一个策略，以衡量这种依赖关系。
#
# 期权成本与本书其他部分采用的股票成本惯例有两点不同。它按期权权利金的比例计量，而非按名义本金的基点计量，因为权利金和名义本金相差超过一个数量级。在持有至到期的构造中，几乎所有头寸都只在入场时支付价差：到期合约按内在价值现金结算，而现金结算不是交易，因此无需跨越退出报价。例外是报价链在到期日前结束的合约，引擎会按最后一次报价的卖价买回，并收取退出价差和佣金。这类头寸占少数，因此此处几乎所有摩擦仍来自入场成交；但下方曲线并非纯粹的入场成本曲线，因为网格会同时改变两项费用：退出时使用的字段也是 `option_spread_fraction`。
#
# 成本变体只用于诊断，不会加入策略选择所依据的候选集合，因为事后改变成本假设并保留最有利结果，是在选择结果，而非测量结果。相关解释见 `18_strategy_analysis`。
#
# **学习目标**
#
# - 用金融工具的报价单位表达交易成本，并说明该单位表示由交易哪一方承担成本。
# - 在声明的成本网格上重复运行固定策略，使敏感性基于配对序列测量，而非从单次运行推断。
# - 不将敏感性扫描纳入选择所依据的候选集合。
#
# **书中参考**：第 18 章
#
# **前置条件**：[`14_risk_management`](14_risk_management.ipynb)，这是最后一个可能向候选池添加运行结果的阶段，但该阶段没有登记任何结果；通过它还依赖 [`13_portfolio_management`](13_portfolio_management.ipynb) 和 [`12_backtest`](12_backtest.ipynb)。本 notebook 是四个回测阶段中的最后一个，在所有选择阶段之后运行，确保之后没有阶段会重新排列此处报告成本敏感性的策略。它读取的是 `12_backtest` 发布的完整基线总体。

# %%
"""执行已声明的标普 500 期权成本敏感性总体。"""

import plotly.express as px
import polars as pl

from case_studies.research import OfficialPopulation, Result, supersedes_for_run
from case_studies.sp500_options.research_workflow import (
    ALL_LABELS,
    open_study,
    preview_baseline_candidates,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.utils.sweep_config import get_htm_cost_cascade
from utils.style import COLORS, show_plotly_with_alt

CASE_STUDY = "sp500_options"
BASELINE_POPULATION = "sp500-options-baseline-validation-v1"
COST_POPULATION = "sp500-options-cost-sensitivity-validation-v1"

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_LABELS: list[str] = []
PREVIEW_MAX_BASELINE_CONFIGS = 0
PREVIEW_COST_FRACTIONS: tuple[float, ...] = (0.203,)
PREVIEW_UNIVERSES: tuple[str, ...] = ("liquid",)
# 本次运行要替代的那一代总体。总体在其名称下不可变，因此成员发生变化的重跑必须说明要替代哪一代；拒绝写入时会指出当前哈希，且只有注册表从未使用过的名称才应留空。本 notebook 之前发布总体时完全没有声明 supersedes，因此首次上游变更导致基线身份改变时，无法登记刚刚计算出的结果——标签缓冲期修正时就发生了这种情况。该值在其授权的运行成功后立即过时，与 `12_backtest` 和 `13_portfolio_management` 中携带的声明相同。
SUPERSEDES_COST_POPULATION: str = ""

# %% [markdown]
# <a id="one-strategy-per-model-family"></a>
#
# ## 每个模型家族一个策略
#
# 扫描对每个模型家族各选一个代表运行，而非使用完整基线总体，因为本节关注的是成本假设如何改变结果，而非哪个模型回答得最好。每个家族选取 Sharpe 最高的基线；若完全并列，则由回测身份打破平局，因此仅凭总体即可复现该选择。
#
# 每个家族都保留一个代表，而非只选整体最优的一个，才能将曲线相互比较：若成本敏感性由模型而非金融工具决定，四条曲线就会分离。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_BASELINE_CONFIGS:
        raise ValueError("canonical execution cannot declare preview reductions")
    population = OfficialPopulation.one(study, name=BASELINE_POPULATION)
    baseline_hashes = population.require_complete()
    baseline = study.backtests.table().filter(pl.col("backtest_hash").is_in(baseline_hashes))
elif EXECUTION_TIER == "preview":
    if not WORKSPACE or not PREVIEW_LABELS or PREVIEW_MAX_BASELINE_CONFIGS < 1:
        raise ValueError(
            "preview execution requires WORKSPACE, PREVIEW_LABELS and PREVIEW_MAX_BASELINE_CONFIGS"
        )
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    baseline = preview_baseline_candidates(
        study, labels=PREVIEW_LABELS, limit=PREVIEW_MAX_BASELINE_CONFIGS
    )
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
if baseline.is_empty() or baseline.filter(~pl.col("complete")).height:
    raise RuntimeError("cost sensitivity requires complete baseline results")
if baseline.get_column("sharpe").null_count():
    raise RuntimeError("a baseline result carries no Sharpe ratio")

representatives = (
    baseline.sort("sharpe", "backtest_hash", descending=[True, False])
    .group_by("family", maintain_order=True)
    .head(1)
    .sort("family")
)

# %% tags=["results"]
representatives.select(
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "sharpe",
    "backtest_hash",
)

# %% [markdown]
# <a id="the-cost-grid"></a>
#
# ## 成本网格
#
# **价差比例**表示入场交易支付报价半价差的比例。网格顶部表示订单跨越完整报价价差；底部则在接近中间价处成交，大致对应于平值股票期权算法交易中实测有效价差与报价价差比率所反映的水平。下方网格列出两端和中间各值。其他所有成本——每份合约的期权佣金、每股股票佣金，以及每次交易标的对冲时支付的半价差——都保持配置值不变，因此每条曲线只改变价差比例这一字段。
#
# **股票池**是同一问题的第二个维度。`full` 按整个平值跨式组合面板给策略定价；`liquid` 则限制为每个决策日该面板中报价半价差最窄的五分之一。`12_backtest` 中的标准策略固定使用 `liquid`；此处会对该限制的成本进行定价，而非假定它没有代价。
#
# 此处每个请求的集中度都固定为策略链自身的值，因此曲线之间可比较。结果不与代表模型对应的基线配对，因为后者持有的股票数量不同。

# %%
cascade = get_htm_cost_cascade(CASE_STUDY)
cost_fractions = tuple(float(value) for value in cascade["cost_fractions"])
universes = tuple(str(value) for value in cascade["universes"])
cost_top_k = int(cascade["top_k"])
if EXECUTION_TIER == "preview":
    cost_fractions = PREVIEW_COST_FRACTIONS
    universes = PREVIEW_UNIVERSES
if not cost_fractions or not universes:
    raise ValueError("cost-sensitivity request axes cannot be empty")
print(f"Spread fractions of the quoted half-spread: {list(cost_fractions)}")
print(f"Universes: {list(universes)}; symbols held per decision date: {cost_top_k}")

# %% [markdown]
# <a id="the-requests"></a>
#
# ## 回测请求
#
# 每个代表模型、股票池和价差比例的组合对应一个请求。每个请求都从代表模型的信号出发，并覆盖三个字段：股票池限制、集中度和价差比例。在同一个代表模型和股票池内，只改变价差比例；这正是形成曲线的条件。
#
# **为何选择这四个比例。** 它们是锚点，而非线性扫描。`1.0` 表示订单跨越完整报价价差，这是可成交限价单在行情不利时所支付的价差。`0.75` 接近有效价差与报价价差之比的总体平均值，代表常规执行。`0.203` 是已报告的平值股票期权算法执行最佳水平，它决定该策略是否可行：若结果仅在此处才存活，就意味着只有执行水平达到目前实测最高水平的交易台才能做到。`0.5` 位于两个中间情形之间，避免仅凭三个点解读曲线。
#
# **股票池维度不是稳健性检查，而是第二个问题。** `full` 对策略选中的所有标的定价；`liquid` 则在每次再平衡时限制为报价半价差最低的五分位。若策略只在流动性子集上扣除成本后仍有收益，它就与上游选出的策略不同、规模也更小。并列报告二者，可避免将其呈现为同一策略仅在更优成本假设下得到的结果。

# %%
request_rows = []
for row in representatives.iter_rows(named=True):
    baseline_result = Result.open(
        study,
        row["backtest_hash"],
        include_preview=EXECUTION_TIER == "preview",
    )
    base_signal = baseline_result.spec()["strategy"]["signal"]
    for universe in universes:
        if universe not in {"full", "liquid"}:
            raise ValueError(f"unsupported option cost universe {universe!r}")
        for fraction in cost_fractions:
            signal = dict(base_signal)
            if universe == "liquid":
                signal["universe_filter"] = "liquid"
            else:
                signal.pop("universe_filter", None)
            signal["top_k"] = cost_top_k
            signal["option_spread_fraction"] = fraction
            request_rows.append(
                {
                    "request_name": f"{row['family']}-{universe}-spread-{fraction:g}",
                    "prediction_hash": row["prediction_hash"],
                    "label": row["label"],
                    "family": row["family"],
                    "universe": universe,
                    "spread_fraction": fraction,
                    "signal": signal,
                    "allocation": None,
                    "risk": None,
                    "costs": None,
                    "chapter": "ch18",
                }
            )
requests = strategy_request_frame(request_rows)
print(
    f"{requests.height} requests: {representatives.height} families x "
    f"{len(universes)} universes x {len(cost_fractions)} fractions"
)

# %% [markdown]
# <a id="execute"></a>
#
# ## 执行
#
# 每个请求都会解析自己的合约，因为股票池限制会改变符合资格的标的，集中度也会改变持有数量。引擎会在发布前验证配对期权生命周期——每份选中合约最终都以现金结算或平仓买回——并验证保留的对冲头寸及所有成本输入。
#
# **每个请求都重新解析合约，才能保证比较诚实，但也会拖慢运行。** 另一种做法——只解析一次，再按不同成本假设重新定价——比较的是同一组合在多个成本假设下的表现，回答的问题比此处所问的更窄：采用流动性股票池限制时，策略持有的不是更便宜的相同期权，而是不同的期权。若不同请求共享同一组合，就会掩盖这种替换，并报告一个策略实际不会持有的投资组合成本。

# %%
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=COST_POPULATION if EXECUTION_TIER == "canonical" else None,
    supersedes=supersedes_for_run(
        study,
        population_name=COST_POPULATION,
        declared=SUPERSEDES_COST_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)
catalog = execution.catalog_rows.sort("request_name")
if catalog.height != requests.height or catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("cost execution did not publish every declared request")

# %% [markdown]
# <a id="what-the-run-produced"></a>
#
# ## 本次运行的结果
#
# 解读每一行时应关注斜率，而非数值水平。斜率反映结果在多大程度上取决于执行质量；相同价差比例下两个股票池之间的差距，体现了流动性限制带来的变化。每个数据点都附有引擎为每次回测登记的区块自助法 Sharpe 区间，下方以 `ci95_lo` 和 `ci95_hi` 报告，因此可以直接从误差棒读取该点是否跨过零，而无需根据标记位置假定。相邻价差比例的区间使用相同的收益序列，因此同一条线上的区间并不独立：它们说明单个点估计的可靠程度，而不说明同一条线上的两个点是否存在差异。

# %%
cost_curve = (
    study.backtests.table(include_preview=EXECUTION_TIER == "preview")
    .select("backtest_hash", "sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi")
    .join(catalog.select("request_name", "backtest_hash"), on="backtest_hash", how="inner")
    .join(
        requests.select("request_name", "family", "universe", "spread_fraction"),
        on="request_name",
        how="inner",
    )
    .sort("family", "universe", "spread_fraction")
)
interval_columns = ["sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi"]
if (
    cost_curve.height != catalog.height
    or cost_curve.select(interval_columns).null_count().sum_horizontal().sum()
):
    raise RuntimeError("the published cost population is missing rows or Sharpe metrics")

# %% tags=["results"]
cost_curve.select(
    "family",
    "universe",
    "spread_fraction",
    "sharpe",
    pl.col("sharpe_ci95_lo").alias("ci95_lo"),
    pl.col("sharpe_ci95_hi").alias("ci95_hi"),
    (pl.col("sharpe_ci95_lo") > 0).alias("clears_zero"),
).sort("family", "universe", "spread_fraction")

# %%
cost_figure = px.line(
    cost_curve.with_columns(
        ci95_upper=pl.col("sharpe_ci95_hi") - pl.col("sharpe"),
        ci95_lower=pl.col("sharpe") - pl.col("sharpe_ci95_lo"),
    ),
    x="spread_fraction",
    y="sharpe",
    color="family",
    line_dash="universe",
    markers=True,
    error_y="ci95_upper",
    error_y_minus="ci95_lower",
    hover_data=["backtest_hash", "sharpe_ci95_lo", "sharpe_ci95_hi"],
)
cost_figure.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
cost_figure.update_layout(
    title="Validation Sharpe against the share of the quoted spread paid on entry",
    height=520,
    width=1000,
    margin=dict(t=70),
    legend_title_text="family / universe",
)
cost_figure.update_xaxes(title_text="Fraction of the quoted option half-spread paid on entry")
cost_figure.update_yaxes(title_text="Validation Sharpe")
show_plotly_with_alt(
    cost_figure,
    "Line chart of validation Sharpe against the fraction of the quoted option half-spread paid "
    "on entry, one line per model family and option universe, each point carrying its "
    "block-bootstrap Sharpe interval as an error bar.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 成本应使用金融工具的报价单位表示。将针对名义本金的基点惯例套用于期权权利金，会按权利金与名义本金之比错误估计摩擦；对于平值跨式组合，该比例很大。
# - 对于持有至到期的头寸，只要实际到达期权到期日，就无需支付退出侧价差，因此几乎所有执行质量差异都体现在入场成交中。这是交易构造的属性，而非模型属性；而且只有真正到期才适用，并非有意持有至到期就够了：若合约报价链提前结束，就会被买回并像其他平仓交易一样支付退出侧成本。
# - 只要敏感性网格不进入策略所依据的选择集合，它才是关于稳健性的证据。一旦能在看到结果后选择成本假设，该网格就变成了搜索。
#
# **已知限制**：价差比例是依据已发表执行研究校准后声明的假设，并非本策略实际达到的成交水平；因此曲线说明在每种假设下结果会如何，而非哪种假设真实成立。对冲价差和两项佣金保持固定，其影响包含在每个数据点中，而非沿某个坐标轴单独变化。
