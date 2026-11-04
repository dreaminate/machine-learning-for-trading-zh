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
# <a id="sp-500-options-equal-weight-baseline-backtests"></a>
#
# # 标普 500 期权：等权基线回测
#
# `06_linear` 至 `09b_patchtst` 中拟合的每个模型都生成了一组决策日预测收益。本 notebook 将每组预测转换为实际交易策略，并衡量其收益，使不同模型家族可以按盈利进行比较，而非仅比较秩相关。
#
# 所有模型使用相同策略，这使比较公平。在每个每周决策日，策略按预测收益排序，保留得分最高的标的，将其限制在流动性较好的期权池中，并为每个标的卖出一份平值跨式组合——同一行权价、同一到期日的一份看涨期权和一份看跌期权——各头寸等权。每份跨式组合都持有至到期，并按内在价值现金结算；每个交易时段收盘时衡量标的 delta，超过阈值时进行对冲。不同请求之间唯一变化的是持有的标的数量。
#
# 本次运行会发布一个命名且不可变的回测结果总体。`13_portfolio_management` 和 `15_costs` 按名称解析该总体并在其基础上开展分析；`18_strategy_analysis` 才会对结果排序和解读。
#
# **学习目标**
#
# - 将已登记的预测集转换为确切的待交易期权合约集合，并核对交易区间与预测评分区间是否相同。
# - 从案例研究配置中读取集中度网格，而非自行选择网格。
# - 将一组回测作为命名总体发布，并在首次回测前固定总体成员，使后续比较不会悄悄增减成员。
#
# **书中参考**：第 16 章
#
# **前置条件**：`06_linear`、`07_gbm`、`08_tabular_dl` 和三个序列模型 notebook 发布的完整官方预测总体。

# %%
"""执行完整的标普 500 期权等权基线总体。"""

import plotly.express as px
import polars as pl

from case_studies.research import supersedes_for_run
from case_studies.sp500_options.research_workflow import (
    ALL_LABELS,
    official_prediction_catalog,
    open_study,
    option_decision_dates,
    option_trade_calendar,
    preview_prediction_candidates,
    run_official_backtest_requests,
    strategy_request_frame,
)
from case_studies.utils.backtest_loaders import load_backtest_prices_for
from case_studies.utils.sweep_config import get_top_k_values_for, get_universe_filters_for
from utils.style import COLORS, show_plotly_with_alt

CASE_STUDY = "sp500_options"
PRIMARY_LABEL = "ret_to_expiry"
BASELINE_POPULATION = "sp500-options-baseline-validation-v1"
MODEL_POPULATIONS = (
    "sp500-options-linear-validation-v1",
    "sp500-options-gbm-validation-v1",
    "sp500-options-tabular-dl-validation-v1",
    "sp500-options-sequence-validation-v1",
)

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_LABELS: list[str] = []
PREVIEW_MAX_PREDICTIONS = 0

# 基线总体在其名称下不可变，因此成员发生变化的运行必须说明它要替代哪一代。任何上游变更只要改变回测身份，就会改变这些成员：此处是 `02_labels` 中修正后的结算规则，它改变了每个训练身份，也改变了下方请求所解析的每项预测。若为首次快照则留空。
SUPERSEDES_BASELINE_POPULATION: str = ""

# %% [markdown]
# <a id="which-predictions-are-traded"></a>
#
# ## 实际交易哪些预测结果
#
# 总体是一个命名的预测集列表，由拟合这些预测的 notebook 写入注册表，此后不可变。按名称解析四个总体，而非查询注册表中碰巧存在的内容，才能保证本次运行可复现：后来出现的预测集不能加入比较；若预期的预测集缺失，则会报错，而非悄悄缩小总体。
#
# 预览运行没有总体可解析，因为预览结果从不加入总体。它会指定交易的标签以及该标签取多少个配置，并由 `preview_prediction_candidates` 从同一 workspace 中预览模型阶段登记的结果里选取。若改为按哈希命名，就会将运行绑定到生成结果的机器，因为哈希是运行的属性，无法预先声明。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
if EXECUTION_TIER == "canonical":
    if PREVIEW_LABELS or PREVIEW_MAX_PREDICTIONS:
        raise ValueError("canonical execution cannot declare preview reductions")
    predictions = official_prediction_catalog(study, MODEL_POPULATIONS)
elif EXECUTION_TIER == "preview":
    if not WORKSPACE or not PREVIEW_LABELS or PREVIEW_MAX_PREDICTIONS < 1:
        raise ValueError(
            "preview execution requires WORKSPACE, PREVIEW_LABELS and PREVIEW_MAX_PREDICTIONS"
        )
    unknown = sorted(set(PREVIEW_LABELS) - set(ALL_LABELS))
    if unknown:
        raise ValueError(f"preview labels this case study does not declare: {unknown}")
    predictions = preview_prediction_candidates(
        study, labels=PREVIEW_LABELS, limit=PREVIEW_MAX_PREDICTIONS
    )
else:
    raise ValueError(f"unsupported execution tier: {EXECUTION_TIER!r}")
if predictions.filter(~pl.col("complete")).height:
    raise RuntimeError("baseline requests contain incomplete predictions")

# %% [markdown]
# 每个模型家族针对每个配置和每个已保存检查点各提供一组预测，因此下表统计四个总体所含的成员数，而不逐项列出成员。

# %% tags=["results"]
population_summary = (
    predictions.group_by("family")
    .agg(
        configurations=pl.col("config_name").n_unique(),
        checkpoints_per_configuration=(pl.len() / pl.col("config_name").n_unique()).round(1),
        prediction_sets=pl.len(),
    )
    .sort("family")
)
population_summary

# %% [markdown]
# <a id="the-interval-the-strategy-trades"></a>
#
# ## 策略实际交易的区间
#
# 回测只有在交易区间与预测评分区间一致时才有意义。此处二者通过构造方式绑定在一起，下表说明各日期所遵循的约定：
#
# - **决策日**——预测集中该周最后一个交易时段，其收盘价是模型获准使用的最后一条信息。若预测集包含周五，则决策日为周五；否则取其前一个交易时段。预测在该日期评分。
# - **入场日**——下一个交易时段的收盘时，此时才实际卖出跨式组合。不会以产生信号的价格成交。
#
# 成交价格使用收盘价而非次日开盘价，因为这份期权链没有开盘价。AlgoSeek 期权数据对每份合约每天只提供一条时段末报价——`LastBidPrice`、`LastAskPrice`、`LastMidPrice`——且不含开盘价、最高价或最低价。因此，次日开盘成交并非本案例研究主动不采用的一种约定，而是数据中不存在的价格。需要明确指出这一点，因为延迟一个交易时段到次日收盘也是更保守的选择，表面上看像是出于保守考虑；若读者认为这是保守起见作出的选择，也会假定它可以放宽，但此处无法放宽。引擎的执行延迟设置为 `execution_delay: next_session_close`，`config/setup.yaml` 记录了这一事实；引擎会将其解析为 `next_bar` 执行模式。
# - **到期日**——头寸在此平仓，以现金按两条腿的内在价值结算。现金结算不是交易，因此到期合约不收取期权平仓价差。若合约报价历史在到期日前结束，则头寸不会持有到期：引擎会按最后一次报价的卖价买回该头寸，并收取平仓价差和佣金，因为完整往返交易中的平仓也会以相同价格进行。
#
# 在此期间，每个交易时段收盘时都会衡量跨式组合的净 delta，只有在其超过阈值时才交易标的对冲头寸。因此，回测用于盯市的价格序列，恰好是入场日至到期日期间每日标的收盘价。
#
# 交易日程来自实际交易的预测，因为引擎从预测集中读取日程：`weekly_friday` 表示预测集中每周最后一个交易时段，因此若某周的预测集未覆盖周五，就在该周周四入场。合约制品包含每个交易时段，而预测集未覆盖的交易时段不会触发入场。
#
# 基于同一原因，下方会先应用股票池筛选。它与价格行执行半连接，因此筛选结果为空的决策日不会由引擎排序；这也可能使某周的最后一个交易时段提前。

# %%
prices = load_backtest_prices_for(CASE_STUDY, PRIMARY_LABEL, split="validation")
universe_filters = get_universe_filters_for(CASE_STUDY)
if universe_filters != ["liquid"]:
    raise ValueError(f"the canonical option universe must be liquid alone, got {universe_filters}")
decision_dates = option_decision_dates(
    study,
    predictions.get_column("prediction_hash"),
    prices=prices,
    signal={"universe_filter": universe_filters[0]},
)
trade_calendar = option_trade_calendar(decision_dates)
sessions = prices.get_column("timestamp").cast(pl.Date).unique().sort().to_frame("session")
# 在窗口接近结束时入场的跨式组合会在最后一个有价格数据的交易时段之后到期，因此持有期仅根据在窗口内开仓且到期的候选头寸计算。
holding = (
    trade_calendar.join(
        sessions.with_row_index("entry_session").rename({"session": "entry_date"}),
        on="entry_date",
        how="inner",
    )
    .join(
        sessions.with_row_index("exit_session").rename({"session": "expiration"}),
        on="expiration",
        how="inner",
    )
    .with_columns((pl.col("exit_session") - pl.col("entry_session") + 1).alias("sessions_held"))
)
if holding.is_empty():
    raise RuntimeError("no candidate straddle resolves to sessions in the validation calendar")
if holding.filter(pl.col("sessions_held") < 2).height:
    raise RuntimeError("a candidate straddle expires on the session it is entered")

# %% [markdown]
# 解读这张图时应看分布范围，而非中心：若策略持有期由到期日历决定，而非选择固定期限，则各笔交易的间隔会有长有短；每多持有一天，Gamma 敞口成本都会继续累积。

# %%
holding_figure = px.histogram(
    holding.select("sessions_held"),
    x="sessions_held",
    nbins=int(holding.get_column("sessions_held").max()),
    color_discrete_sequence=[COLORS["blue"]],
)
holding_figure.update_layout(
    title="Sessions from entry to expiration across candidate straddles",
    height=420,
    width=900,
    bargap=0.05,
    margin=dict(t=70),
)
holding_figure.update_xaxes(title_text="Trading sessions held")
holding_figure.update_yaxes(title_text="Candidate straddles")
show_plotly_with_alt(
    holding_figure,
    "Histogram of the number of trading sessions each candidate straddle is held from entry "
    "to expiration, over the validation period.",
)

# %% [markdown]
# <a id="how-many-symbols-to-hold"></a>
#
# ## 持有多少只股票
#
# `top_k` 表示每个决策日策略卖出跨式组合的股票数量。它是下方请求中唯一变化的字段，在分散化和流动性之间取舍：较小的 `top_k` 会将组合集中于模型评分最高的标的；较大的值则会把信号分散到模型排序把握较低的标的。网格来自 `config/setup.yaml`，因此本 notebook 展示扫描过程，而非自行选择网格。
#
# 股票池筛选是另一项限制，此处不会对其进行扫描。`setup.yaml` 将标准策略固定为流动性较好的子集——每个决策日按报价半价差最窄筛选期权面板中前五分之一的标的——因为完整期权面板上的往返成本会耗尽策略收取的权利金。`15_costs` 会比较完整面板与流动性子集的成本。

# %%
n_symbols = prices.get_column("symbol").n_unique()
top_k_values = get_top_k_values_for(CASE_STUDY, PRIMARY_LABEL, n_symbols)
if not top_k_values:
    raise ValueError(
        f"backtest.sweep.top_k_grid[{PRIMARY_LABEL!r}] declares no value below the "
        f"{n_symbols} symbols quoted in the validation universe"
    )
print(f"Universe: {n_symbols} symbols quoted, restricted to the liquid subset each date")
print(f"Concentration grid: {top_k_values} symbols held per decision date")

# %% [markdown]
# <a id="the-requests"></a>
#
# ## 回测请求
#
# 每组预测和每种集中度对应一个请求。每个请求都完整携带信号定义——排序方法、保留的股票数量和股票池限制——因此实际运行的策略由请求决定，而非环境中的默认值。持有至到期的要求由下游强制执行：若请求声明提前平仓，就会被拒绝，而不会执行。

# %%
request_rows = []
for row in predictions.iter_rows(named=True):
    for top_k in top_k_values:
        request_rows.append(
            {
                "request_name": f"{row['prediction_hash']}-top{top_k}-liquid",
                "prediction_hash": row["prediction_hash"],
                "label": row["label"],
                "top_k": top_k,
                "signal": {
                    "method": "equal_weight_top_k",
                    "top_k": top_k,
                    "direction": "long_only",
                    "long_short": False,
                    "universe_filter": "liquid",
                },
                "allocation": None,
                "risk": None,
                "costs": None,
                "chapter": "ch16",
            }
        )
requests = strategy_request_frame(request_rows)
print(f"{requests.height} requests: {predictions.height} prediction sets x {len(top_k_values)} k")

# %% [markdown]
# <a id="execute"></a>
#
# ## 执行
#
# 每个请求都会将预测解析为确切的期权合约，并在计算任何损益前将解析结果作为决策制品发布，因此交易记录与收益记录相互独立。随后，引擎每天按两条腿的中间价估值，以内在价值结算，在交易时段之间延续对冲头寸，并在实际进行对冲交易的每个时段收取期权入场价差及标的对冲价差。
#
# 标准运行会在首次回测前计算并写入总体成员。因此，即使运行中断，恢复后仍会继续同一总体，而不会发布一个更小的总体。

# %%
execution = run_official_backtest_requests(
    study,
    requests,
    population_name=BASELINE_POPULATION if EXECUTION_TIER == "canonical" else None,
    supersedes=supersedes_for_run(
        study,
        population_name=BASELINE_POPULATION,
        declared=SUPERSEDES_BASELINE_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)
catalog = execution.catalog_rows.sort("request_name")
if catalog.height != requests.height or catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("baseline execution did not publish every declared request")

# %% [markdown]
# <a id="what-the-run-produced"></a>
#
# ## 本次运行的结果
#
# 下方 Sharpe 比率是此次扫描的原始结果。此处不对其排序，也不偏好任何配置：选择配置需要了解各估计值的不确定性及被搜索的配置数量，这些内容由 `18_strategy_analysis` 计算。

# %%
published = (
    study.backtests.table(include_preview=EXECUTION_TIER == "preview")
    .filter(pl.col("backtest_hash").is_in(catalog.get_column("backtest_hash").to_list()))
    .select("family", "config_name", "sharpe", "backtest_hash")
    .join(catalog.select("request_name", "backtest_hash"), on="backtest_hash", how="inner")
    .join(requests.select("request_name", "top_k"), on="request_name", how="inner")
    .drop("request_name")
)
if published.height != catalog.height or published.get_column("sharpe").null_count():
    raise RuntimeError("the published baseline population is missing rows or Sharpe metrics")

# %% tags=["results"]
baseline_spread = (
    published.group_by("family", "top_k")
    .agg(
        backtests=pl.len(),
        sharpe_median=pl.col("sharpe").median(),
        sharpe_min=pl.col("sharpe").min(),
        sharpe_max=pl.col("sharpe").max(),
    )
    .sort("family", "top_k")
)
baseline_spread

# %%
sharpe_figure = px.strip(
    published.with_columns(concentration=pl.col("top_k").cast(pl.String)).sort("family", "top_k"),
    x="sharpe",
    y="family",
    color="concentration",
    hover_data=["config_name", "backtest_hash"],
    color_discrete_sequence=[COLORS["blue"], COLORS["amber"], COLORS["copper"]],
)
sharpe_figure.add_vline(x=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
sharpe_figure.update_layout(
    title="Validation Sharpe of the equal-weight baseline, by family and concentration",
    height=520,
    width=1000,
    margin=dict(t=70),
    legend_title_text="symbols held",
)
sharpe_figure.update_xaxes(title_text="Validation Sharpe")
sharpe_figure.update_yaxes(title_text="Model family")
show_plotly_with_alt(
    sharpe_figure,
    "Strip plot of validation Sharpe for every equal-weight baseline backtest, one row per "
    "model family, coloured by the number of symbols held per decision date.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 只有将预测集解析为特定日期的具体合约后，它才成为一个策略；解析结果会作为独立制品发布，以便将交易记录与其收益分开保存。
# - 执行前固定总体成员，后续 notebook 才能说明比较涵盖了全部成员：成员不会因意外重跑而增加，也不会因运行失败而减少。
# - 此处唯一变化的自由度是集中度网格。配置权重、成本假设和风险覆盖层分别在各自 notebook 中调整，因此两个结果之间的差异可归因于一个字段。
#
# **已知限制**：所有结果都是验证期估计值，均未附带区间，因此此处无法据此断言哪个模型家族或集中度更好。流动性股票池限制是沿用配置的建模假设，其成本由 `15_costs` 量化，而非在此检验。
