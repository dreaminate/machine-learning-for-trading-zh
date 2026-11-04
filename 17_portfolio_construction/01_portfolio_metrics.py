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
# <a id="portfolio-performance-analysis"></a>
#
# # 组合绩效分析
#
# **Docker 镜像**：`ml4t`
#
# `ml4t-diagnostic` 用于计算组合报告所需的风险收益指标、回撤区间和基准相对统计量，并替代了已停止维护的 pyfolio。这里分析的是 `case_studies/etfs/run_log/registry.db` 中记录的验证集 Sharpe 最高的 ETF 配置回测。运行时会通过 `resolve_best_backtest_runs(...)` 查找，因此指标始终反映当前验证集 Sharpe 最高的配置器，而非某个写死的哈希值。组合日收益从案例研究的运行日志中加载，所以以下每项指标都可追溯到真实 ETF 数据上已登记且考虑成本的引擎回测。验证集排名用于选择产物；此处展示的收益序列用于诊断策略，而不是重新进行无偏的模型选择估计。
#
# **学习目标**：
# - 计算汇总统计量（Sharpe、Sortino、Calmar、最大回撤）。
# - 分析可配置窗口上的滚动绩效指标。
# - 分析回撤并跟踪恢复期。
# - 将策略绩效与基准进行比较（alpha、beta、IR）。
# - 分析市场压力时期的事件表现。
#
# **书中对应内容**：第17章第17.3节（组合评价指标）。
#
# **前置条件**：必须先运行 ETF 案例研究（`case_studies/etfs/`），生成 `run_log/backtest/<hash>/daily_returns.parquet`。

# %%
"""计算 ETF 组合的风险收益指标、回撤和压力时期表现。"""

import hashlib
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl

# 导入 ml4t-diagnostic
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.evaluation.portfolio_analysis import (
    alpha_beta,
    annual_return,
    annual_volatility,
    calmar_ratio,
    conditional_var,
    information_ratio,
    max_drawdown,
    omega_ratio,
    stability_of_timeseries,
    value_at_risk,
)
from ml4t.diagnostic.metrics import sharpe_ratio, sortino_ratio
from ml4t.diagnostic.visualization import (
    combine_figures_to_html,
    create_portfolio_dashboard,
)

from case_studies.utils.registry.queries import resolve_best_backtest_runs
from data import load_etfs
from utils.paths import get_case_study_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 五项设置决定分析对象。若不设置 `BACKTEST_HASH`，本 notebook 就不会指定某个策略，而是从案例研究注册表中选择：它会选出以21个交易日远期收益为目标、验证集 Sharpe 最高的配置阶段回测。这样分析会跟随案例研究当前生成的结果，而不是使用下次重建时可能过期的哈希值。若将其设为12字符哈希，则可固定指定一个回测。
#
# `BENCHMARK_SYMBOL` 指定计算 alpha、beta 和捕获比率时所用的基准；它应当是该策略可能选择持有的替代对象。对于配置美国上市 ETF 的策略，SPY 是一个覆盖面广的美国股票基金。`ETF_LABEL` 指定案例研究模型预测的目标，这样即使案例研究拟合了多个目标，注册表查询也不会产生歧义。

# %% tags=["parameters"]
BACKTEST_HASH = None
BENCHMARK_SYMBOL = "SPY"
ETF_CASE_STUDY = "etfs"
ETF_LABEL = "fwd_ret_21d"
SEED = 42

# %%
set_global_seeds(SEED)

OUTPUT_DIR = get_output_dir(17, "portfolio_metrics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="1-strategy-and-benchmark-returns"></a>
#
# ## 1. 策略收益与基准收益
#
# 我们从已登记的 ETF 案例研究配置回测中加载组合日收益序列，并使用 SPY 作为基准。本 notebook 不会硬编码 `prediction_hash` 或 `backtest_hash`，而是查询 `registry.db` 并调用 `resolve_best_backtest_runs()`，选择验证集 Sharpe 最高的配置阶段运行。因此，分析对象是当前案例研究流程根据真实样本外数据排名第一的 ETF 配置策略；完整规格见 `case_studies/etfs/run_log/backtest/<hash>/spec.json`。回测产物已包含登记的佣金、滑点和下一根柱成交假设；本 notebook 不会再次扣除成本。

# %%
# 在选择已登记产物前记录不可变的注册表。
registry_path = get_case_study_dir(ETF_CASE_STUDY) / "run_log" / "registry.db"
registry_sha256 = hashlib.sha256(registry_path.read_bytes()).hexdigest()
print(f"ETF registry SHA-256: {registry_sha256}")

# 除非 Papermill 注入了哈希值，否则从注册表中解析回测哈希。
if BACKTEST_HASH is None:
    best_runs = resolve_best_backtest_runs(
        case_study=ETF_CASE_STUDY,
        label=ETF_LABEL,
        split="validation",
        stage="allocation",
        top_n=1,
    )
    if best_runs.is_empty():
        raise RuntimeError(
            f"No allocation-stage backtests found for {ETF_CASE_STUDY}/{ETF_LABEL} on "
            "validation. Run the ETF case study (Ch16/17 stages) before this notebook."
        )
    best_row = best_runs.row(0, named=True)
    BACKTEST_HASH = best_row["backtest_hash"]
    backtest_spec = json.loads(best_row["spec_json"])
    execution = backtest_spec["backtest_config"]["execution"]
    commission = backtest_spec["backtest_config"]["commission"]
    slippage = backtest_spec["backtest_config"]["slippage"]
    allocator = backtest_spec["strategy"]["allocation"]
    if execution["execution_mode"] != "next_bar":
        raise RuntimeError("Selected backtest is not a causal next-bar execution artifact")
    print(
        f"Resolved highest-validation-Sharpe allocation backtest: {BACKTEST_HASH} "
        f"(prediction={best_row['prediction_hash']}, Sharpe={best_row['sharpe']:.3f})"
    )
    print(
        f"Registered assumptions: allocator={allocator['method']}, top_k={allocator['top_k']}, "
        f"execution={execution['execution_mode']}/{execution['execution_price']}, "
        f"commission={commission['model']}, slippage={slippage['model']}"
    )
else:
    print(f"Using user-pinned BACKTEST_HASH={BACKTEST_HASH}")

# %%
# 从已登记的回测中加载策略日收益。
backtest_dir = get_case_study_dir(ETF_CASE_STUDY) / "run_log" / "backtest" / BACKTEST_HASH
returns_path = backtest_dir / "daily_returns.parquet"
if not returns_path.exists():
    raise FileNotFoundError(
        f"Backtest daily returns not found at {returns_path}. Re-run the ETF case "
        "study (see case_studies/etfs/) before this notebook."
    )

strategy_df = (
    pl.read_parquet(returns_path)
    .rename({"daily_return": "strategy"})
    .with_columns(pl.col("timestamp").cast(pl.Date))
    .sort("timestamp")
)
# 删除交易开始前 daily_return == 0 的前置时间窗（首次再平衡之前）。
first_active = strategy_df.filter(pl.col("strategy") != 0)["timestamp"].min()
if first_active is None:
    raise RuntimeError(f"Registered backtest {BACKTEST_HASH} contains no active strategy returns")
strategy_df = strategy_df.filter(pl.col("timestamp") >= first_active)

strategy_returns = strategy_df.to_pandas().set_index("timestamp")["strategy"].astype(float)
strategy_returns.index = pd.to_datetime(strategy_returns.index)

# %%
# 加载相同时间窗内的 SPY 基准。
spy_lo, spy_hi = strategy_returns.index.min(), strategy_returns.index.max()
spy_data = (
    load_etfs()
    .filter(
        (pl.col("symbol") == BENCHMARK_SYMBOL)
        & (pl.col("timestamp") >= pl.lit(str(spy_lo.date())).str.to_datetime())
        & (pl.col("timestamp") <= pl.lit(str(spy_hi.date())).str.to_datetime())
    )
    .sort("timestamp")
)
spy_prices = spy_data.select(["timestamp", "close"]).to_pandas().set_index("timestamp")["close"]
spy_returns = spy_prices.pct_change().dropna()

# 按日期交集对齐两个序列。
common = strategy_returns.index.intersection(spy_returns.index)
strategy_returns = strategy_returns.loc[common].rename("Strategy")
spy_returns = spy_returns.loc[common]

print(
    f"Strategy: {len(strategy_returns):,} days  ({strategy_returns.index[0].date()} → {strategy_returns.index[-1].date()})"
)
print(f"Benchmark: {BENCHMARK_SYMBOL}, {len(spy_returns):,} days")

# %% [markdown]
# <a id="2-setting-up-the-analysis"></a>
#
# ## 2. 设置分析参数
#
# 以下每项指标都基于相同的三个输入计算：策略日收益、基准日收益以及对应日期。因此，这里将这些输入统一绑定，而不是逐个传给各函数。另有两个参数属于设定值，而非数据。
#
# **无风险利率**是在计算比率前扣除的收益率。这里将其设为零，因此以下 Sharpe 和 Sortino 仅在现金没有收益的情况下才表示超额现金收益；在覆盖2022至2023年的时间窗内，现金并非没有收益，所以这些比率略显偏高。对基准应用相同利率，**并不会**让比较结果保持不变。Sharpe 为 $(\mu - r_f)/\sigma$，所以利率提高 $\Delta$ 后，每个序列的 Sharpe 都会降低 $\Delta/\sigma$；波动率较低的序列降幅*更大*。两个序列中较稳健的一个会损失更多比率值，因此排名可能改变：在 $r_f = 0$ 时排名靠前的低波动序列，在两者都扣除现实的现金利率后，可能落后于波动更大的序列。Sortino 也不具有不变性，而且不是简单除法：`periodic_sortino_ratio` 会根据扣除利率*之后*的收益衡量下行偏差，因此利率提高时，分子缩小、分母增大。结果只会使比率下降——即使策略收益低于现金、分子为负，原本可能预期这两种影响会相互抵消，结果也仍然如此——但下降幅度并不是某个 $\Delta$ 除以一个量，所以应将两种比率的敏感度视为性质不同，而不要假设 Sharpe 的运算方式也适用于 Sortino。共同利率不会影响信息比率，因为它基于主动收益计算，也就是两个序列的差值；在计算比率前，对两个序列应用的利率会相互抵消。
#
# **每年期数**是年化时使用的乘数基础。日频权益收益按252个交易时段计算。改用365不会让每个年化数值以相同幅度变化，因为这里涉及两种不同的缩放方式：波动率及基于波动率构造的比率按期数平方根缩放，因此会乘以两种期数之比的平方根，大约提高五分之一；而复合年收益则将每期收益加1后乘方，指数就是期数，因此其变化取决于实际增长率，而非固定倍数。

# %%
# 创建分析对象。
RISK_FREE_RATE = 0.0  # 年化利率；设置为现金利率即可衡量超额现金收益
PERIODS_PER_YEAR = 252  # 每年的交易时段数，即这些收益所采用的频率

analysis = PortfolioAnalysis(
    returns=strategy_returns.values,
    benchmark=spy_returns.values,
    dates=strategy_returns.index,
    risk_free=RISK_FREE_RATE,
    periods_per_year=PERIODS_PER_YEAR,
)

print(f"Daily returns analysed: {len(strategy_returns):,} sessions")
print(f"Measured against: {BENCHMARK_SYMBOL}")
print(f"Annual risk-free rate subtracted before every ratio: {RISK_FREE_RATE:.2%}")
print(f"Periods a year used to annualize: {PERIODS_PER_YEAR}")

# %% [markdown]
# <a id="3-summary-statistics"></a>
#
# ## 3. 汇总统计量
#
# 概览表包含避免误导所需的最少信息：收益及其对应的波动率、以波动率为分母的两个比率、过程中的最大损失，以及三个基准相对指标。只报告收益无法说明为此承担了多少风险；只报告 Sharpe 比率，则会掩盖收益恢复前路径曾跌得多深。

# %%
# 计算所有指标。
metrics = analysis.compute_summary_stats()

headline_metrics = pd.DataFrame(
    {
        "Total Return": [f"{metrics.total_return:.2%}"],
        "Annual Return": [f"{metrics.annual_return:.2%}"],
        "Annual Volatility": [f"{metrics.annual_volatility:.2%}"],
        "Sharpe": [f"{metrics.sharpe_ratio:.3f}"],
        "Sortino": [f"{metrics.sortino_ratio:.3f}"],
        "Max Drawdown": [f"{metrics.max_drawdown:.2%}"],
        "Alpha": [f"{metrics.alpha:.2%}" if metrics.alpha is not None else "N/A"],
        "Beta": [f"{metrics.beta:.3f}" if metrics.beta is not None else "N/A"],
        "Information Ratio": [
            f"{metrics.information_ratio:.3f}" if metrics.information_ratio is not None else "N/A"
        ],
    },
    index=[BACKTEST_HASH],
)
headline_metrics

# %% [markdown]
# <a id="what-each-metric-is-sensitive-to"></a>
#
# ### 各指标对什么因素敏感
#
# 上述九项指标回答不同的问题，每一项都忽略了另一项能够捕捉的某些信息。它们的区别在于分母：收益除以什么，决定了指标能捕捉哪种不利结果。
#
# | 指标 | 收益除以什么 | 无法观察什么 |
# |--------|---------------------------|--------------------|
# | **Sharpe ratio** | 总波动率 | 波动来自哪一侧——上涨带来的意外收益与亏损受到同样惩罚。 |
# | **Sortino ratio** | 仅亏损的波动率 | 亏损持续了多久，或路径跌得多深。 |
# | **Calmar ratio** | 最大峰谷损失 | 除该次回撤之外的所有信息。 |
# | **Omega ratio** | 按概率加权的亏损总量 | 不反映顺序：相同收益无论如何排序，结果都相同。 |
# | **Tail ratio** | 最严重亏损的幅度与最大收益的对比 | 分布中部的大部分情况。 |
# | **Alpha** | 不除以任何量——它是扣除基准变动所能解释部分后的收益。 | 产生该超额收益的偏离幅度是大还是小。 |
# | **Information ratio** | 相对于基准的偏离波动率 | 发生这些偏离时市场的方向。 |
# | **Up capture** | 基准在上涨期间的收益 | 基准下跌期间的任何情况。 |
# | **Down capture** | 基准在下跌期间的收益 | 基准上涨期间的任何情况。 |
#
# 没有任何阈值能让其中一项指标单独变得“好”。对日频交易的策略而言，Sharpe 为1并不稀奇；对持仓一个季度的策略而言则很难达到。相同数值若分别根据三年和三十年数据计算，含义也不同，因为估计值的标准误差会随样本量平方根增大而缩小。此表用于综合解读这些指标：所有指标都表现良好的策略，与仅在 Sharpe 上得分较高的策略，表现机制并不相同。

# %% [markdown]
# <a id="4-rolling-metrics"></a>
#
# ## 4. 滚动指标
#
# 整段回测的单个 Sharpe 比率，是策略经历过的所有市场环境的平均结果。在移动窗口内重新计算，可以看出该平均值描述的是稳定过程，还是中间发生切换的两种不同状态；这正是投资期限有限的投资者真正关心的问题。
#
# 此处使用三个窗口，在分辨率和噪声之间取舍。21个交易时段大约是一个日历月：它能在数周内反映变化，但其 Sharpe 估计会大幅波动，因为基于21个观测值计算的比率，其标准误差接近比率本身。63个时段是一个季度，252个时段是一年；年度窗口会平滑掉大多数单独事件，因此通常要在状态变化发生数月后才会有所反应。结合观察这三个窗口，才能区分策略本身的变化和短期运气。

# %%
# 计算滚动指标。
ROLLING_WINDOWS = [21, 63, 252]  # 大约相当于一个月、一个季度和一年的交易时段

rolling = analysis.compute_rolling_metrics(
    windows=ROLLING_WINDOWS,
    metrics=["sharpe", "volatility", "returns"],
)

print(f"Sharpe, volatility and return recomputed over windows of {rolling.windows} sessions.")

# %%
# 绘制滚动 Sharpe 比率。
fig = go.Figure()

for window in ROLLING_WINDOWS:
    if window in rolling.sharpe:
        sharpe_series = rolling.sharpe[window]
        fig.add_trace(
            go.Scatter(
                x=strategy_returns.index,
                y=sharpe_series.to_numpy(),
                name=f"{window}d Rolling",
                opacity=0.8,
            )
        )

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], opacity=0.3)
fig.add_hline(
    y=1, line_dash="dot", line_color=COLORS["amber"], opacity=0.3, annotation_text="Sharpe = 1"
)
fig.add_hline(
    y=2, line_dash="dot", line_color=COLORS["positive"], opacity=0.3, annotation_text="Sharpe = 2"
)

fig.update_layout(
    title="Rolling Sharpe ratio over 21-, 63- and 252-session windows",
    xaxis_title="Date",
    yaxis_title="Sharpe Ratio",
    height=450,
    legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
)
show_plotly_with_alt(
    fig,
    "Three lines of rolling Sharpe ratio against date, over 21, 63 and 252 sessions. The 21-session line swings across the whole vertical range while the 252-session line stays within a narrow band.",
)

# %%
# 绘制滚动波动率（年化）。
fig = go.Figure()

for window in ROLLING_WINDOWS:
    if window in rolling.volatility:
        vol_series = rolling.volatility[window]
        fig.add_trace(
            go.Scatter(
                x=strategy_returns.index,
                y=vol_series.to_numpy() * 100,
                name=f"{window}d Rolling",
                opacity=0.8,
            )
        )

fig.update_layout(
    title="Annualized rolling volatility over 21-, 63- and 252-session windows",
    xaxis_title="Date",
    yaxis_title="Volatility (%)",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Three lines of annualized rolling volatility against date, over 21, 63 and 252 sessions, with the shortest window spiking far above the other two during market stress.",
)

# %% [markdown]
# <a id="5-drawdown-analysis"></a>
#
# ## 5. 回撤分析
#
# **回撤**是累计价值从峰值到重新达到该峰值之前最低点的损失，以峰值的一定比例表示。这代表投资者若在最不利时点买入，实际经历的损失；它会像波动率无法做到的那样影响是否放弃策略的决定，因为波动率是对称的，而回撤不是。
#
# 三个数值可以描述一次回撤：跌了多深、用了多久触底，以及用了多久才回到原有峰值。人们通常忽略最后一项，但它决定策略是否值得继续持有——同样的损失，若两个月后恢复和四年后恢复，数值相同，经历却不同。下面两种持续时间都按交易时段而非日历日计算，因为收益序列就是按这一时间网格记录的。

# %%
# 计算回撤分析。
drawdown = analysis.compute_drawdown_analysis(top_n=5)

deepest = pd.DataFrame(
    [
        {
            "Depth": f"{dd.depth * 100:.2f}%",
            "Peak": dd.peak_date.date(),
            "Valley": dd.valley_date.date(),
            "Recovered": dd.recovery_date.date() if dd.recovery_date else "not yet",
            "Peak to valley (sessions)": dd.duration_days,
            "Valley to peak (sessions)": dd.recovery_days
            if dd.recovery_days is not None
            else "still under",
        }
        for dd in drawdown.top_drawdowns
    ],
    index=pd.RangeIndex(1, len(drawdown.top_drawdowns) + 1, name="Rank"),
)
deepest


# %% [markdown]
# 上面的 `compute_drawdown_analysis` 返回回撤区间；下方图表则需要每个日期对应的回撤数值，也就是连续计算同一指标。`DrawdownResult` 已将其保存为 `underwater_curve`；这里仍然写出计算过程，因为只需三步——复合收益、记录历史最高值、计算当前值与最高值的差距——看过一次定义后，本章的所有回撤图就都容易理解了。基准也需要同样的曲线，而它没有对应的分析对象，因此这个函数有两重用途。
#
# 同时用两种方式计算，也是验证库所用定义与上文一致的最简方法，因此这里断言两者相等，而不是想当然地认为它们一致。


# %%
def compute_drawdown_series(returns: pd.Series) -> pd.Series:
    """计算回撤时间序列。"""
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    return drawdown


dd_series = compute_drawdown_series(strategy_returns)
dd_benchmark = compute_drawdown_series(spy_returns)

np.testing.assert_allclose(
    dd_series.to_numpy(), drawdown.underwater_curve.to_numpy(), rtol=0, atol=1e-12
)
print("Hand-derived underwater curve matches DrawdownResult.underwater_curve.")

# %%
# 绘制水下曲线。
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=dd_series.index,
        y=dd_series * 100,
        name="Strategy",
        fill="tozeroy",
        line=dict(color=COLORS["negative"], width=1),
    )
)

fig.add_trace(
    go.Scatter(
        x=dd_benchmark.index,
        y=dd_benchmark * 100,
        name="Benchmark (SPY)",
        line=dict(color=COLORS["neutral"], width=1, dash="dash"),
    )
)

fig.update_layout(
    title="Underwater curves for the strategy and the SPY benchmark",
    xaxis_title="Date",
    yaxis_title="Drawdown (%)",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Two underwater curves against date, the strategy filled to zero and the benchmark dashed, each showing the percentage below its own running peak.",
)

# %%
# 回撤分布。
fig = px.histogram(
    dd_series * 100,
    nbins=50,
    title="Distribution of the strategy's daily drawdown",
    labels={"value": "Drawdown (%)", "count": "Frequency"},
)
fig.add_vline(
    x=metrics.max_drawdown * 100,
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text=f"Max DD: {metrics.max_drawdown * 100:.1f}%",
)
fig.update_layout(height=350, showlegend=False)
show_plotly_with_alt(
    fig,
    "Histogram of the strategy's daily drawdown, concentrated near zero with a thin tail reaching the maximum drawdown marked by a vertical line.",
)

# %% [markdown]
# <a id="6-monthly-and-annual-returns"></a>
#
# ## 6. 月收益与年收益
#
# 将日收益复合到月末和年末，可以回答汇总统计量无法回答的问题：总收益集中在少数几个期间的程度有多高。年度收益主要由两个月贡献的策略，与以同样速度稳步取得相同收益的策略大不相同；但根据整个样本计算的 Sharpe 比率无法区分两者。

# %%
# 计算月收益。
monthly = analysis.compute_monthly_returns()
monthly_df = monthly.to_pandas()  # 将 Polars 数据转换为 pandas

print("Monthly Return Statistics:")
print(f"  Mean:   {monthly_df['monthly_return'].mean() * 100:.2f}%")
print(f"  Std:    {monthly_df['monthly_return'].std() * 100:.2f}%")
print(f"  Best:   {monthly_df['monthly_return'].max() * 100:.2f}%")
print(f"  Worst:  {monthly_df['monthly_return'].min() * 100:.2f}%")

# %% [markdown]
# 下方热力图将同一月收益序列按“年份 × 月份”排列。纵向查看一列，可判断某个日历月份是否持续表现较好或较差；横向查看一行，则可看出某一年的收益有多少集中在少数月份。

# %%
monthly_df["year"] = monthly_df["year"].astype(int)
monthly_df["month"] = monthly_df["month"].astype(int)

heatmap_data = (
    monthly_df.pivot(index="year", columns="month", values="monthly_return") * 100
)  # 转换为百分比

# 月份名称
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

fig = go.Figure(
    data=go.Heatmap(
        z=heatmap_data.values,
        x=month_names,
        y=heatmap_data.index,
        colorscale=[
            [0.0, COLORS["negative"]],
            [0.5, COLORS["silver"]],
            [1.0, COLORS["positive"]],
        ],
        zmid=0,
        text=np.round(heatmap_data.values, 1),
        texttemplate="%{text:.1f}%",
        textfont={"size": 10},
        colorbar=dict(title="Return %"),
    )
)

fig.update_layout(
    title="Monthly return by year and calendar month",
    xaxis_title="Month",
    yaxis_title="Year",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Heatmap of monthly returns, years down the vertical axis and calendar months across, red for losses and green for gains, with each cell labelled.",
)

# %%
# 年收益比较。
annual = analysis.compute_annual_returns()
annual_df = annual.to_pandas()  # 将 Polars 数据转换为 pandas

# 同时计算基准的年度收益。
spy_annual = spy_returns.groupby(spy_returns.index.year).apply(lambda x: (1 + x).prod() - 1)

# 创建对比图。
fig = go.Figure()

fig.add_trace(
    go.Bar(
        x=annual_df["year"],
        y=annual_df["annual_return"] * 100,
        name="Strategy",
        marker_color=COLORS["blue"],
    )
)

fig.add_trace(
    go.Bar(
        x=spy_annual.index,
        y=spy_annual.values * 100,
        name="Benchmark (SPY)",
        marker_color=COLORS["silver_muted"],
    )
)

fig.update_layout(
    title="Annual return, strategy against the SPY benchmark",
    xaxis_title="Year",
    yaxis_title="Return (%)",
    barmode="group",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Grouped bars of annual return for the strategy and for SPY, one pair per calendar year.",
)

# %% [markdown]
# <a id="7-benchmark-relative-analysis"></a>
#
# ## 7. 基准相对分析
#
# 将策略日收益对基准收益进行回归，可将收益拆分为两部分。**Beta** 是斜率：市场每变动一个单位，策略平均变动多少。**Alpha** 是年化截距：市场变动无法解释的那部分收益。
#
# Beta 决定了 alpha 是否值得关注。Beta 为1且没有 alpha 的策略复现了指数；beta 为0.5且没有 alpha 的策略只复现了一半指数表现，另一半资金处于闲置状态。下面的两个界限——低于1五分之一和高于1五分之一——是对“敞口明显低于市场”和“敞口明显高于市场”的常用标记，除此之外并无特殊意义，只是标出了市场自身变动幅度的五分之一。

# %%
alpha, beta = alpha_beta(
    strategy_returns.values, spy_returns.values, periods_per_year=PERIODS_PER_YEAR
)

print(f"Alpha: {alpha * 100:.2f}% (annualized)")
print(f"Beta:  {beta:.3f}")

# 解读。
if beta < 0.8:
    beta_interp = "Defensive (low market exposure)"
elif beta > 1.2:
    beta_interp = "Aggressive (high market exposure)"
else:
    beta_interp = "Neutral (market-like exposure)"
print(f"       {beta_interp}")

# %% [markdown]
# **跟踪误差**是两个收益序列之差的波动率，**信息比率**则以该差值的平均值除以跟踪误差。两者合起来用于判断偏离基准是否值得：策略可能大幅跑赢基准，但偏离的波动也可能太大，以至于超额收益与运气无法区分。
#
# 信息比率应像 t 统计量一样解读，因为在 $T$ 年的时间范围内，它实际就是如此：乘以 $\sqrt{T}$ 后，约等于平均主动收益的 t 统计量。因此，信息比率为0.5并持续四年，大约只比零高一个标准误差；这就是为什么该数值必须结合时间跨度才有意义。

# %%
active_returns = strategy_returns.values - spy_returns.values
tracking_error = active_returns.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)
ir = information_ratio(
    strategy_returns.values, spy_returns.values, periods_per_year=PERIODS_PER_YEAR
)

years = len(strategy_returns) / PERIODS_PER_YEAR
print(f"Tracking Error:    {tracking_error * 100:.2f}% (annualized)")
print(f"Information Ratio: {ir:.3f}  over {years:.1f} years")
print(f"Implied t-statistic on the average active return: {ir * np.sqrt(years):.2f}")

# %% [markdown]
# **捕获比率**按基准涨跌方向拆分比较。上行捕获率是基准上涨期间策略收益与基准收益的比值；下行捕获率则在基准下跌期间以同样方式计算。若某策略捕获了五分之四的上行收益和一半的下行幅度，那么单个 alpha 数值无法表达这种特征。
#
# 按惯例，捕获比率采用月频而非日频，因此在计算比率前，会将两个序列都复合至月末。频率本身就是定义的一部分：同一策略按日频和月频计算时得分可能不同，因为基准一个月最终上涨、但其中下跌三周的情况，在日频是一段上行，在月频则被视为上涨。
#
# 此比率取这两类期间的*平均收益*之比。`ml4t.diagnostic` 提供的 `up_down_capture` 则是两个复合财富因子的比值；在下跌期间，这会反转解读方向：若基准下跌的每个月里，策略的跌幅都只有基准的一半，那么策略实际只承受了一半下行，但复合形式会报告超过全部下行的数值，因为两个乘积都低于1，较大的分子会使比率超过1。下行捕获率超过1，本应表示策略跌得比市场更多。因此，应使用平均值之比。

# %%
strat_monthly = strategy_returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
bench_monthly = spy_returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
up_months, down_months = bench_monthly > 0, bench_monthly < 0
up_capture = strat_monthly[up_months].mean() / bench_monthly[up_months].mean()
down_capture = strat_monthly[down_months].mean() / bench_monthly[down_months].mean()

print("Capture ratios, on monthly periods:")
print(f"  Up Capture:   {up_capture * 100:.1f}%")
print(f"  Down Capture: {down_capture * 100:.1f}%")

# 两者的差值体现了不对称性：若为正，说明策略在基准上涨月份中保留的收益多于在基准下跌月份中保留的收益。
capture_spread = up_capture - down_capture
print(f"  Spread (up - down): {capture_spread * 100:.1f}pp")

# %%
# 滚动 Beta
rolling_beta = pd.Series(index=strategy_returns.index, dtype=float)

window = PERIODS_PER_YEAR  # 一年的交易时段
for i in range(window, len(strategy_returns)):
    strat_window = strategy_returns.iloc[i - window : i].values
    bench_window = spy_returns.iloc[i - window : i].values
    _, beta_i = alpha_beta(strat_window, bench_window)
    rolling_beta.iloc[i] = beta_i

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=rolling_beta.index,
        y=rolling_beta,
        name="Rolling 1Y Beta",
        line=dict(color=COLORS["copper"], width=2),
    )
)

fig.add_hline(
    y=1, line_dash="dash", line_color=COLORS["neutral"], annotation_text="Beta = 1 (Market)"
)
fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"], opacity=0.3)

fig.update_layout(
    title="Rolling one-year beta against the SPY benchmark",
    xaxis_title="Date",
    yaxis_title="Beta",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Rolling one-year beta against SPY plotted against date, with reference lines at one and zero.",
)

# %% [markdown]
# <a id="8-risk-metrics-var-cvar"></a>
#
# ## 8. 风险指标（VaR、CVaR）
#
# 给定置信水平的**风险价值（Value at Risk）**，是被一定比例时段超过的损失阈值。以二十分之一的概率解读，它表示每20个交易日中有1天的亏损会更严重；以百分之一的概率解读，它表示100个交易日中最差一天超过的损失水平。下面两个数值都是从收益序列本身计算出的经验分位数：先对收益排序，再取对应分位数，不假设其服从任何分布。

# %%
# 风险价值。
var_95 = value_at_risk(strategy_returns.values, confidence=0.95)
var_99 = value_at_risk(strategy_returns.values, confidence=0.99)

print("Value at Risk, from the sample's own return distribution:")
print(f"  95% VaR: {var_95 * 100:.2f}% (daily)")
print(f"  99% VaR: {var_99 * 100:.2f}% (daily)")
breaches = int((strategy_returns.values < var_95).sum())
print(f"  Days worse than the VaR: {breaches:,} of {len(strategy_returns):,}")

# %% [markdown]
# VaR 指出尾部从何处开始，却不说明尾部内部的情况：最差一天损失几个百分点的策略，与最差一天损失十倍的策略，可能具有相同的 VaR。**条件 VaR**也称预期损失，是超过该阈值的那些损失的平均值，因此可以区分这两种情况。这就是风险报告同时给出两者的原因。
#
# 两者都根据本样本自身的历史计算，都不是预测；而数千个观测值中的百分之一分位数，只依赖其中几十个观测值。

# %%
cvar_95 = conditional_var(strategy_returns.values, confidence=0.95)
cvar_99 = conditional_var(strategy_returns.values, confidence=0.99)

print("Conditional VaR, the average loss on the days that breached VaR:")
print(f"  95% CVaR: {cvar_95 * 100:.2f}% (daily)")
print(f"  99% CVaR: {cvar_99 * 100:.2f}% (daily)")

# %%
# 可视化收益分布和 VaR。
fig = go.Figure()

# 收益直方图。
fig.add_trace(go.Histogram(x=strategy_returns * 100, nbinsx=100, name="Daily Returns", opacity=0.7))

# VaR 参考线——错开标注的纵向位置，避免它们在顶部重叠。
fig.add_vline(
    x=var_95 * 100,
    line_dash="dash",
    line_color=COLORS["amber"],
    annotation_text="95% VaR",
    annotation_position="top right",
)
fig.add_vline(
    x=var_99 * 100,
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text="99% VaR",
    annotation_position="bottom right",
)
fig.add_vline(
    x=cvar_95 * 100,
    line_dash="dot",
    line_color=COLORS["copper"],
    annotation_text="95% CVaR",
    annotation_position="top left",
)

fig.update_layout(
    title="Daily return distribution with value at risk and conditional VaR",
    xaxis_title="Daily Return (%)",
    yaxis_title="Frequency",
    height=400,
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Histogram of daily strategy returns with vertical lines marking the value at risk at two "
    "confidence levels and the conditional value at risk further into the left tail.",
)

# %% [markdown]
# <a id="9-event-analysis"></a>
#
# ## 9. 事件分析
#
# 汇总统计量会对策略经历过的所有市场环境取平均，因此无法说明投资者记得的那些具体时期。分别计算策略和基准在五个指定窗口中的累计收益——两次崩盘、两次复苏和一次信贷事件——可以检验 beta 和捕获比率所暗示的防御特征在实际考验中是否成立。
#
# 这五个窗口是事后选择的，因此该分析属于描述而非检验。每个窗口的边界都按该事件通常采用的日期确定；策略在窗口之外的表现由其他各节衡量。

# %%
# 定义市场压力时期。
STRESS_PERIODS = {
    "COVID Crash (2020)": ("2020-02-19", "2020-03-23"),
    "COVID Recovery": ("2020-03-23", "2020-08-31"),
    "2022 Bear Market": ("2022-01-03", "2022-10-12"),
    "2023 Banking Crisis": ("2023-03-01", "2023-03-31"),
    "2023 Rally": ("2023-10-27", "2023-12-29"),
}


def analyze_period(returns: pd.Series, benchmark: pd.Series, start: str, end: str):
    """分析指定时期的收益。"""
    period_ret = returns.loc[start:end]
    period_bench = benchmark.loc[start:end]

    if len(period_ret) == 0:
        return None

    cum_ret = (1 + period_ret).prod() - 1
    cum_bench = (1 + period_bench).prod() - 1
    excess = cum_ret - cum_bench

    return {
        "strategy_return": cum_ret,
        "benchmark_return": cum_bench,
        "excess_return": excess,
        "days": len(period_ret),
    }


# %%
period_results = []
for name, (start, end) in STRESS_PERIODS.items():
    result = analyze_period(strategy_returns, spy_returns, start, end)
    if result:
        result["period"] = name
        period_results.append(result)
        print(f"\n{name}:")
        print(f"  Strategy:  {result['strategy_return'] * 100:+.2f}%")
        print(f"  Benchmark: {result['benchmark_return'] * 100:+.2f}%")
        print(f"  Excess:    {result['excess_return'] * 100:+.2f}%")

# %%
# 可视化压力时期的表现。
if period_results:
    period_df = pd.DataFrame(period_results)

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=period_df["period"],
            y=period_df["strategy_return"] * 100,
            name="Strategy",
            marker_color=COLORS["blue"],
        )
    )

    fig.add_trace(
        go.Bar(
            x=period_df["period"],
            y=period_df["benchmark_return"] * 100,
            name="Benchmark",
            marker_color=COLORS["silver_muted"],
        )
    )

    fig.update_layout(
        title="Cumulative return over five stress and recovery windows",
        yaxis_title="Return (%)",
        barmode="group",
        height=450,
    )
    show_plotly_with_alt(
        fig,
        "Grouped bars of cumulative return for the strategy and the benchmark over five named stress and recovery windows.",
    )

# %% [markdown]
# <a id="10-stability-analysis"></a>
#
# ## 10. 稳定性分析
#
# 此处的**稳定性**指的是累计价值曲线对时间进行线性拟合后的 R²。数值接近1，表示曲线接近直线，这正是策略以稳定速度复利时的表现；数值较低，则说明相同的总收益是分阶段取得的。该指标描述的是路径，而非收益本身：策略若在一个月内翻倍、此后四年横盘，稳定性得分仍会很差，但它毕竟已经翻倍。
#
# R² 较高并不意味着路径平稳。对八年复利曲线拟合的直线，即使期间出现持续数月的回撤，拟合优度也可能几乎不变；因此应结合第5节的回撤表解读此数值，而不是用它取代回撤表。

# %%
# 收益稳定性（累计收益对时间回归的 R²）。
stability = stability_of_timeseries(strategy_returns.values)
print(f"Stability (R²): {stability:.3f}")

# %%
# 累计收益及趋势线。
cumulative = (1 + strategy_returns).cumprod()

# 拟合趋势线。
x = np.arange(len(cumulative))
coeffs = np.polyfit(x, cumulative, 1)
trend = np.polyval(coeffs, x)

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=cumulative.index,
        y=cumulative,
        name="Cumulative Return",
        line=dict(color=COLORS["blue"], width=2),
    )
)

fig.add_trace(
    go.Scatter(
        x=cumulative.index,
        y=trend,
        name=f"Trend (R² = {stability:.3f})",
        line=dict(color=COLORS["negative"], dash="dash"),
    )
)

fig.update_layout(
    title="Cumulative return with a fitted linear trend",
    xaxis_title="Date",
    yaxis_title="Cumulative Return",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Cumulative return against date with a fitted straight trend line overlaid, the two diverging where the path deviates from steady compounding.",
)

# %% [markdown]
# <a id="11-full-performance-report"></a>
#
# ## 11. 完整绩效报告
#
# 上文在介绍每类统计量的推导理由时，分别进行了计算。将它们汇总成一张表，并按衡量对象分组——收益、风险、收益与风险的比率，以及相对于基准的比较——就是向未跟随推导过程的读者提交报告时应采用的形式。

# %%
# 构建汇总表。
summary_data = {"Category": [], "Metric": [], "Value": []}


def add_metric(category: str, name: str, value: str) -> None:
    summary_data["Category"].append(category)
    summary_data["Metric"].append(name)
    summary_data["Value"].append(value)


# %%
returns_metrics = [
    ("Total Return", f"{metrics.total_return * 100:.2f}%"),
    ("Annual Return (CAGR)", f"{metrics.annual_return * 100:.2f}%"),
    ("Best Month", f"{monthly_df['monthly_return'].max() * 100:.2f}%"),
    ("Worst Month", f"{monthly_df['monthly_return'].min() * 100:.2f}%"),
]
risk_metrics = [
    ("Annual Volatility", f"{metrics.annual_volatility * 100:.2f}%"),
    ("Max Drawdown", f"{metrics.max_drawdown * 100:.2f}%"),
    ("95% VaR (Daily)", f"{var_95 * 100:.2f}%"),
    ("95% CVaR (Daily)", f"{cvar_95 * 100:.2f}%"),
]
risk_adjusted_metrics = [
    ("Sharpe Ratio", f"{metrics.sharpe_ratio:.3f}"),
    ("Sortino Ratio", f"{metrics.sortino_ratio:.3f}"),
    ("Calmar Ratio", f"{metrics.calmar_ratio:.3f}"),
    ("Omega Ratio", f"{metrics.omega_ratio:.3f}"),
]
benchmark_metrics = []
if metrics.alpha is not None:
    benchmark_metrics = [
        ("Alpha", f"{metrics.alpha * 100:.2f}%"),
        ("Beta", f"{metrics.beta:.3f}"),
        ("Tracking Error", f"{tracking_error * 100:.2f}%"),
        ("Information Ratio", f"{metrics.information_ratio:.3f}"),
        ("Up Capture (monthly)", f"{up_capture * 100:.1f}%"),
        ("Down Capture (monthly)", f"{down_capture * 100:.1f}%"),
    ]
other_metrics = [
    ("Stability (R²)", f"{stability:.3f}"),
    ("Win Rate", f"{metrics.win_rate * 100:.1f}%"),
    ("Profit Factor", f"{metrics.profit_factor:.2f}"),
]

# %%
for name, value in returns_metrics:
    add_metric("Returns", name, value)
for name, value in risk_metrics:
    add_metric("Risk", name, value)
for name, value in risk_adjusted_metrics:
    add_metric("Risk-Adjusted", name, value)
for name, value in benchmark_metrics:
    add_metric("Benchmark", name, value)
for name, value in other_metrics:
    add_metric("Other", name, value)

# %%
summary_df = pd.DataFrame(summary_data)
summary_df

# %% [markdown]
# 四组指标回答四种不同问题，不能互相替代。应将 alpha 与 beta、跟踪误差和信息比率一并解读：若正 alpha 来自波动性远高于自身收益的偏离，就不能证明主动持仓值得采取。然后再通过两个捕获比率判断剩余表现来自哪里——是在上涨市场中跟得上，还是在下跌市场中损失较少。

# %% [markdown]
# <a id="12-the-same-metrics-one-at-a-time"></a>
#
# ## 12. 逐个计算相同的指标
#
# 上面的类通过一次绑定计算了所有指标。每项指标也可通过一个直接接收收益数组的函数单独计算；若要在其他地方核验某个数值，而不创建分析对象，就可以使用这些函数。下面的数值与表格中的相同，只是采用了另一种计算方式。

# %%
# 示例：不使用 PortfolioAnalysis 类计算指标。
returns_arr = strategy_returns.values
benchmark_arr = spy_returns.values

print("Standalone Metric Functions:")
print(f"  sharpe_ratio():       {sharpe_ratio(returns_arr):.3f}")
print(f"  sortino_ratio():      {sortino_ratio(returns_arr):.3f}")
print(f"  calmar_ratio():       {calmar_ratio(returns_arr):.3f}")
print(f"  omega_ratio():        {omega_ratio(returns_arr):.3f}")
print(f"  max_drawdown():       {max_drawdown(returns_arr) * 100:.2f}%")
print(f"  annual_return():      {annual_return(returns_arr) * 100:.2f}%")
print(f"  annual_volatility():  {annual_volatility(returns_arr) * 100:.2f}%")

# %% [markdown]
# <a id="13-portfolio-dashboard-pyfolio-replacement"></a>
#
# ## 13. 组合仪表板（替代 Pyfolio）
#
# 该库提供 `create_portfolio_dashboard()`，只需一次调用即可生成完整的绩效分析报告。这是生产环境中对 pyfolio 的 `create_full_tear_sheet()` 的替代实现。

# %%
tear_sheet = create_portfolio_dashboard(
    analysis,
    theme="default",
    include_benchmark=True,
    height_per_row=350,
)

print("Tear sheet generated.")
print(f"  Figures included: {list(tear_sheet.figures.keys())}")

# %% [markdown]
# <a id="reading-what-the-dashboard-computed"></a>
#
# ### 查看仪表板计算结果
#
# 仪表板携带自身的指标对象。下面的图表由该对象生成；先打印其中的数值，可以确认两者描述的是同一序列——它们就是第3节已经计算出的数值，只是通过另一条路径得到。

# %%
ts = tear_sheet.metrics
print(
    f"Sharpe: {ts.sharpe_ratio:.3f}  |  Sortino: {ts.sortino_ratio:.3f}  |  Calmar: {ts.calmar_ratio:.3f}"
)
print(f"Annual Return: {ts.annual_return * 100:.2f}%  |  Max DD: {ts.max_drawdown * 100:.2f}%")
print(f"Alpha: {ts.alpha * 100:.2f}%  |  Beta: {ts.beta:.3f}  |  IR: {ts.information_ratio:.3f}")

# %% [markdown]
# `tear_sheet.show()` 会按顺序渲染所有图表。如果报告只需要其中一部分，就应按名称单独取出；这也便于设置每张图的标题和供屏幕阅读器使用的替代文本，因为仅凭收益数据无法确定这些内容。

# %%
dashboard_titles = {
    "Cumulative Returns": "Cumulative return, strategy against the SPY benchmark",
    "Drawdown": "Strategy underwater curve",
    "Monthly Returns Heatmap": "Monthly return by year and calendar month",
}
dashboard_alt = {
    "Cumulative Returns": (
        "Two cumulative return paths against date, the strategy and the SPY benchmark, "
        "both compounding upward and separating over the sample."
    ),
    "Drawdown": (
        "The strategy's underwater curve against date, plotted as the percentage below the "
        "running peak, with its deepest fall during the 2020 crash."
    ),
    "Monthly Returns Heatmap": (
        "Heatmap of monthly return, years down the vertical axis and calendar months "
        "across, coloured red for losses and green for gains."
    ),
}
for name, title in dashboard_titles.items():
    fig = tear_sheet.figures[name]
    fig.update_layout(
        title=title,
        paper_bgcolor=COLORS["bg_light"],
        plot_bgcolor=COLORS["bg_light"],
    )
    show_plotly_with_alt(fig, dashboard_alt[name])

# %% [markdown]
# <a id="saving-the-dashboard-as-a-file"></a>
#
# ### 将仪表板保存为文件
#
# `save_html` 会将所有图表及指标写入一个文件，无需安装 Python 即可在浏览器中打开。`include_plotlyjs="cdn"` 会在文件打开时从网络加载绘图库，从而减小文件体积；除非文件必须离线使用，否则这是更合适的取舍。

# %%
# 导出为 HTML（可独立打开并分享的文件）。
html_path = OUTPUT_DIR / "portfolio_dashboard.html"
tear_sheet.save_html(html_path, include_plotlyjs="cdn")
print(f"Dashboard saved to: {html_path.name}")

# %% [markdown]
# <a id="14-assembling-a-custom-report"></a>
#
# ## 14. 组装自定义报告
#
# 上面的仪表板内容固定，图表及其顺序均由它决定。若报告面向没有阅读 notebook 的读者，通常需要重新选择图表，并在每幅图旁配上一句说明，指出应关注什么。`combine_figures_to_html` 会将此处已创建的图表和说明文字写入一个独立文件。

# %%
# 收集前面为自定义报告创建的图表。
custom_figures = []
custom_sections = []

# %% [markdown]
# 第一个自定义部分关注组合相对于基准的累计增长。

# %%
# 添加累计收益图。
fig_cum = go.Figure()
fig_cum.add_trace(
    go.Scatter(
        x=strategy_returns.index,
        y=(1 + strategy_returns).cumprod(),
        name="Strategy",
        line=dict(color=COLORS["blue"], width=2),
    )
)
fig_cum.add_trace(
    go.Scatter(
        x=spy_returns.index,
        y=(1 + spy_returns).cumprod(),
        name="Benchmark (SPY)",
        line=dict(color=COLORS["neutral"], width=1, dash="dash"),
    )
)
fig_cum.update_layout(
    title="Cumulative return, strategy against the SPY benchmark",
    xaxis_title="Date",
    yaxis_title="Cumulative Return",
    height=400,
)
custom_figures.append(fig_cum)
custom_sections.append(
    {
        "title": "Strategy Performance",
        "text": f"The strategy achieved a total return of {metrics.total_return * 100:.1f}% "
        f"vs benchmark return of {((1 + spy_returns).prod() - 1) * 100:.1f}%. "
        f"Sharpe ratio: {metrics.sharpe_ratio:.2f}.",
        "figure_index": 0,
    }
)

# %% [markdown]
# 第二部分汇总回撤深度和恢复情况。

# %%
# 添加回撤图。
fig_dd = go.Figure()
fig_dd.add_trace(
    go.Scatter(
        x=dd_series.index,
        y=dd_series * 100,
        fill="tozeroy",
        line=dict(color=COLORS["negative"], width=1),
        name="Drawdown",
    )
)
fig_dd.update_layout(
    title="Strategy underwater curve",
    xaxis_title="Date",
    yaxis_title="Drawdown (%)",
    height=350,
)
custom_figures.append(fig_dd)
custom_sections.append(
    {
        "title": "Risk Analysis",
        "text": f"Maximum drawdown reached {metrics.max_drawdown * 100:.1f}%. "
        f"The strategy has a Calmar ratio of {metrics.calmar_ratio:.2f}.",
        "figure_index": 1,
    }
)

# %% [markdown]
# 将组装好的图表和说明文字导出为独立 HTML 报告。

# %%
# 生成自定义报告。
report_path = OUTPUT_DIR / "custom_strategy_report.html"
combine_figures_to_html(
    figures=custom_figures,
    title="Strategy Performance Report",
    sections=custom_sections,
    output_file=report_path,
    theme="default",
    include_toc=True,
)
print(f"Custom report saved to: {report_path.name}")

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行的结果
#
# 本次分析的策略是 ETF 案例研究当前按验证集 Sharpe 排名第一的配置回测；其哈希、配置器、成本模型和执行约定均在第1节打印，本 notebook 的每个数值都基于这一产物。第11节的汇总表列出了完整指标集合。表中的三组数值值得放在一起解读：年化收益与取得该收益时的年化波动率；最大回撤与用回撤衡量收益的 Calmar 比率；以及 alpha、beta 和跟踪误差——后两者说明收益来自多少市场敞口和主动偏离。
#
# 第4节的滚动图揭示了汇总数字隐藏的情况。如果252个时段的 Sharpe 与21个时段的 Sharpe 在较长时期内相互背离，那么汇总值就是两种不同状态的平均结果，而非单一过程的描述。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **单个比率无法描述完整的收益路径。** Sharpe 用总波动率除收益，因此既不能说明路径跌了多深，也不能说明低迷持续了多久；它还会把上涨带来的意外收益当作成本。应同时报告最大回撤和 Sortino 比率，因为它们各自忽略的信息不同。
# 2. **滚动指标揭示状态依赖。** 汇总 Sharpe 可能为正，但滚动窗口却显示出持续的负收益期——这对投资期限有限的投资者是一个重要警示。
# 3. **基准比较将 alpha 与 beta 区分开来。** Alpha、beta、跟踪误差和信息比率必须结合解读。上行/下行捕获率揭示了汇总 alpha 无法体现的不对称敞口。
# 4. **压力时期分析用于检验稳健性。** 最大回撤和事件分析图将汇总绩效分数转化为投资者关心的时点和恢复情况问题。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - **一个策略、一个基准、一个样本。** 此处每个数值都描述单一历史区间中的一次回测。没有任何数值附带置信区间；尤其是 Sharpe 的标准误差接近 1/sqrt(years)，因此若两个策略只在几年数据中相差零点几，这些证据并不能将它们区分开来。
# - **策略是按验证集 Sharpe 选出的。** 对候选者排序后，再报告排名第一策略的统计量，会高估其表现，因为排序过程本身使用了与该统计量相同类型的噪声。本 notebook 是对已选产物的诊断，并非对该产物未来收益的无偏估计。
# - **压力时期是人工指定的。** 第9节的五个窗口是因为它们属于已知事件才被选中，因此这种选择具有回顾性。它们展示策略在这些时期的表现，但不能证明策略在一般压力环境中的表现。
# - **VaR 和 CVaR 是经验分位数。** 两者都从样本自身的分布中读取，因此千分之一的单日分位数依赖几十个观测值，也都不会外推到历史最差日之外。
# - **无风险利率为零。** 因此，扣除无风险利率的比率表示超额于零的收益，而非超额现金收益；只要现金本可产生收益，这种处理就会使比率显得偏高。
#
# **下一步**：第17至19章会使用这些指标评估资产配置方法、交易成本影响和风险控制。
#
# **书中对应内容**：第17.3节介绍了完整的评价框架。
