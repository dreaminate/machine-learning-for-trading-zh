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
# # 生存者偏差识别与量化
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
# 在 1962—2018 年 Quandl/Wiki 美国股票历史面板上量化生存者偏差。对 2010—2017 年间
# 离开股票池的 777 只股票，使用 Monte Carlo 模拟退市结果；比较仅包含幸存股票的等权组合
# 与三个按 CRSP 经验比例校准的终止收益情景，并报告各情景下的偏差。
#
# ## 学习目标
# - 在真实数据集中区分退市股票与幸存股票。
# - 构造三个按 CRSP 校准的退市情景，即 2010—2020 年经验情景、牛市情景和压力期情景，
#   并分析预期终止收益。
# - 运行向量化 Monte Carlo，为偏差估计给出分位数区间。
# - 区分*生存记录完整性*与*股票池完整性*；后者检查新上市流入和覆盖衰减。
#
# ## 对应章节
# 第 2 章 §2.3 数据质量框架中的生存者偏差。本 notebook 第 7 节生成的 Matplotlib
# 图 2.2 面板即书中插图。
#
# ## 前置条件
# - `ML4T_DATA_PATH` 下已有 Quandl/Wiki 美国股票 Parquet。
# - 可使用 loader `data.load_us_equities`。

# %%
"""生存者偏差识别：量化股票历史数据中的偏差。"""

import time
from datetime import date, timedelta

import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl

from data import load_us_equities
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值。第 2 章 §2.3 引用的 Monte Carlo
# 偏差估计以 `SEED=42` 为基准；修改随机种子会改变报告数值。
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# ## 1. 读取并分析美国股票数据
#
# 美国股票数据集保留了包括退市股票在内的历史数据。

# %%
# 读取美国股票数据
wiki = load_us_equities()

print(f"Dataset shape: {wiki.shape}")
print(f"Date range: {wiki['timestamp'].min()} to {wiki['timestamp'].max()}")
print(f"Total unique stocks: {wiki['symbol'].n_unique()}")

# %%
# 分析股票记录结束时间，即潜在退市日期
stock_lifespans = wiki.group_by("symbol").agg(
    [
        pl.col("timestamp").min().alias("first_date"),
        pl.col("timestamp").max().alias("last_date"),
        pl.len().alias("trading_days"),
        pl.col("adj_close").sort_by("timestamp").last().alias("final_price"),
        pl.col("adj_close").sort_by("timestamp").first().alias("initial_price"),
    ]
)

dataset_end = wiki["timestamp"].max()
# 同时兼容 datetime 与 date 类型
dataset_end_date = dataset_end.date() if hasattr(dataset_end, "timestamp") else dataset_end
print(f"Dataset end date: {dataset_end_date}")

stock_lifespans = stock_lifespans.with_columns(
    [
        (pl.col("last_date").dt.date() < dataset_end_date).alias("is_delisted"),
        ((pl.col("last_date") - pl.col("first_date")).dt.total_days() / 365.25).alias(
            "years_traded"
        ),
    ]
)

# %%
# 统计幸存股票与退市股票数量
n_total = stock_lifespans.height
n_survivors = stock_lifespans.filter(~pl.col("is_delisted")).height
n_delisted = stock_lifespans.filter(pl.col("is_delisted")).height

print(f"\nTotal stocks: {n_total:,}")
print(f"Survivors (to {dataset_end_date}): {n_survivors:,} ({n_survivors / n_total * 100:.1f}%)")
print(f"Delisted: {n_delisted:,} ({n_delisted / n_total * 100:.1f}%)")

# %%
# 退市日期分布
delisted_stocks = stock_lifespans.filter(pl.col("is_delisted"))

delisted_by_year = (
    delisted_stocks.with_columns([pl.col("last_date").dt.year().alias("delist_year")])
    .group_by("delist_year")
    .count()
    .sort("delist_year")
)

print("\nDelistings by year (2000+):")
print(delisted_by_year.filter(pl.col("delist_year") >= 2000))

# %% [markdown]
# ## 2. 定义退市情景
#
# 根据文献中的退市结果估计构造情景。

# %%
# Monte Carlo 配置
N_SIMS = 1000  # 每个情景的模拟次数，用于估计分位数区间

# %%
# 情景定义基于 2010—2020 年 CRSP 经验数据
# 来源：
#   - Eckbo & Lithell (2025), "Merger-Driven Listing Dynamics", JFQA
#   - Doidge, Karolyi, Stulz (2017), "Are There Too Few Publicly Listed Firms?"
#   - World Federation of Exchanges (2025), Global Delisting Trends
#
# 核心事实：美国退市中 M&A 占约 65%，实际破产不足 1%；“Cause”退市主要是低股价、
# 延迟申报等合规失败。

SCENARIOS = {
    "Empirical 2010-2020": {
        "description": "CRSP empirical rates (Eckbo & Lithell 2025)",
        # 表 A1 的 Panel B 给出的 2,805 次退市占比
        "cause_share": 0.257,  # 25.7%，合规或经营失败
        "acquisition_share": 0.655,  # 65.5%，M&A，包括私有化交易
        "other_share": 0.088,  # 8.8%，自愿退出或原因未知
        # 终止收益率
        "cause_return": -0.60,  # 合规失败时股价通常已经很低
        "acquisition_return": 0.25,  # 典型 M&A 溢价
        "other_return": 0.0,  # 按市场价格退出
    },
    "Bull Market": {
        "description": "High M&A activity (2014-2018 pattern)",
        "cause_share": 0.18,  # 景气期 Cause 退市占比较低
        "acquisition_share": 0.73,  # 2018 年 M&A 占比峰值
        "other_share": 0.09,
        "cause_return": -0.50,
        "acquisition_return": 0.30,  # 竞价收购带来更高溢价
        "other_return": 0.0,
    },
    "Stress Period": {
        "description": "Higher distress (2010, 2020 pattern)",
        "cause_share": 0.32,  # Cause 退市占比上升
        "acquisition_share": 0.53,  # M&A 减少，接近 2020 年低点
        "other_share": 0.15,  # 自愿退出增加
        "cause_return": -0.80,  # 压力期结果更差
        "acquisition_return": 0.15,  # 收购溢价下降
        "other_return": -0.10,
    },
}

# %%
# 展示各情景及预期终止收益率
print("Delisting Return Scenarios (Empirical, CRSP 2010-2020):")
print("=" * 70)
for name, params in SCENARIOS.items():
    expected = (
        params["cause_share"] * params["cause_return"]
        + params["acquisition_share"] * params["acquisition_return"]
        + params["other_share"] * params["other_return"]
    )
    print(f"\n{name}: {params['description']}")
    print(
        f"  Cause (compliance): {params['cause_share'] * 100:.1f}% @ {params['cause_return'] * 100:+.0f}%"
    )
    print(
        f"  Acquisition (M&A):  {params['acquisition_share'] * 100:.1f}% @ {params['acquisition_return'] * 100:+.0f}%"
    )
    print(
        f"  Other (voluntary):  {params['other_share'] * 100:.1f}% @ {params['other_return'] * 100:+.0f}%"
    )
    print(f"  Expected terminal return: {expected * 100:+.1f}%")

# %% [markdown]
# ## 3. 组合收益计算
#
# 先预计算 Monte Carlo 各次模拟之间不变的部分，模拟循环中只改变终止收益分配。


# %% [markdown]
# ### 预计算组合结构
#
# 一次性构造日频收益、权重与退市事件结构，使 Monte Carlo 只需改变终止收益分配。

# %% [markdown]
# ### 构造收益查询表
# 按日期预索引日收益，使模拟中的查询复杂度为 O(1)。


# %%
def _build_returns_data(data):
    """计算日收益，并构造按日期索引的查询字典。"""
    returns_data = (
        data.sort(["symbol", "timestamp"])
        .with_columns(
            (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1).alias(
                "daily_return"
            )
        )
        .filter(pl.col("daily_return").is_not_null())
    )
    dates = returns_data.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()
    daily_returns_by_date = {}
    for d in dates:
        day = returns_data.filter(pl.col("timestamp") == d)
        daily_returns_by_date[d] = dict(
            zip(day["symbol"].to_list(), day["daily_return"].to_list(), strict=False)
        )
    return returns_data, dates, daily_returns_by_date


# %% [markdown]
# ### 预计算组合结构
# 一次性构造日频收益、权重与退市事件结构，使 Monte Carlo 只改变终止收益分配。


# %%
def precompute_portfolio_structure(
    data: pl.DataFrame,
    delisted_symbols: list[str],
    last_dates: dict,
) -> tuple[list, list, pl.DataFrame]:
    """预计算 Monte Carlo 所需日频组合结构，包括基础收益和每日退市事件。"""
    returns_data, dates, daily_returns_by_date = _build_returns_data(data)

    last_dates_normalized = {
        sym: dt.date() if hasattr(dt, "timestamp") else dt for sym, dt in last_dates.items()
    }
    active_symbols = set(
        returns_data.filter(pl.col("timestamp") == dates[0])["symbol"].unique().to_list()
    )
    daily_info = []
    delisted_set = set(delisted_symbols)

    for current_date in dates:
        day_returns = daily_returns_by_date.get(current_date, {})
        n_active = len(active_symbols)
        weight = 1.0 / n_active if n_active > 0 else 0.0
        base_return = sum(weight * day_returns[s] for s in active_symbols if s in day_returns)

        delistings_today = []
        cur_date_norm = current_date.date() if hasattr(current_date, "timestamp") else current_date
        for symbol in list(active_symbols):
            if symbol not in day_returns and symbol in delisted_set:
                symbol_last = last_dates_normalized.get(symbol)
                if symbol_last is not None and cur_date_norm > symbol_last:
                    delistings_today.append((symbol, weight))
                    active_symbols.discard(symbol)

        daily_info.append(
            {"timestamp": current_date, "base_return": base_return, "delistings": delistings_today}
        )

    return daily_info, dates, returns_data


# %% [markdown]
# ### 计算有偏组合
#
# 只使用幸存股票计算收益，不加入终止事件。


# %%
def calculate_biased_portfolio(returns_data: pl.DataFrame, survivor_symbols: list[str]) -> float:
    """计算只含幸存股票、且无终止事件的有偏组合收益。"""
    survivor_returns = returns_data.filter(pl.col("symbol").is_in(survivor_symbols))
    dates = survivor_returns.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()

    # 简单等权：逐日计算平均收益并复利累积
    portfolio_value = 100.0
    for d in dates:
        day_returns = survivor_returns.filter(pl.col("timestamp") == d)["daily_return"]
        if len(day_returns) > 0:
            portfolio_value *= 1 + day_returns.mean()

    return (portfolio_value / 100 - 1) * 100


# %% [markdown]
# ### Monte Carlo 模拟
#
# 随机分配 Cause、Acquisition、Other 三类退市结果，计算组合收益并量化偏差不确定性。


# %%
def run_monte_carlo_efficient(
    daily_info: list,
    dates: list,
    delisted_symbols: list[str],
    biased_return: float,
    scenarios: dict,
    n_sims: int = 1000,
) -> dict:
    """通过改变终止收益分配，对生存者偏差执行 Monte Carlo 模拟。"""
    # 第 2 章 §2.3 图表依赖该随机种子；模块级 `set_global_seeds` 负责本调用前的其他随机过程。
    np.random.seed(SEED)
    scenario_results = {}
    n_delisted = len(delisted_symbols)

    for scenario_name, params in scenarios.items():
        bias_distribution = []

        for _ in range(n_sims):
            # 使用 NumPy 随机选择快速分配结果：Cause 为合规失败，Acquisition 为 M&A，
            # Other 为自愿退出
            outcomes = np.random.choice(
                ["cause", "acquisition", "other"],
                size=n_delisted,
                p=[params["cause_share"], params["acquisition_share"], params["other_share"]],
            )

            # 构造终止收益字典
            terminal_returns = {}
            for symbol, outcome in zip(delisted_symbols, outcomes, strict=False):
                if outcome == "cause":
                    terminal_returns[symbol] = params["cause_return"]
                elif outcome == "acquisition":
                    terminal_returns[symbol] = params["acquisition_return"]
                else:
                    terminal_returns[symbol] = params["other_return"]

            # 遍历预计算的 `daily_info`，快速计算组合价值
            portfolio_value = 100.0
            for day_info in daily_info:
                day_return = day_info["base_return"]
                # 加入当日退市股票的终止收益贡献
                for symbol, weight in day_info["delistings"]:
                    day_return += weight * terminal_returns.get(symbol, 0.0)
                portfolio_value *= 1 + day_return

            unbiased_return = (portfolio_value / 100 - 1) * 100
            bias = biased_return - unbiased_return
            bias_distribution.append(bias)

        # 计算分布统计量
        bias_array = np.array(bias_distribution)
        scenario_results[scenario_name] = {
            "bias_median": np.median(bias_array),
            "bias_p10": np.percentile(bias_array, 10),
            "bias_p90": np.percentile(bias_array, 90),
            "bias_mean": np.mean(bias_array),
            "bias_std": np.std(bias_array),
            "bias_distribution": bias_array,
            "n_sims": n_sims,
            "expected_cause": int(n_delisted * params["cause_share"]),
            "expected_acquisition": int(n_delisted * params["acquisition_share"]),
            "expected_other": int(n_delisted * params["other_share"]),
        }

    return scenario_results


# %% [markdown]
# ### 单一终止收益分配下的组合价值
#
# 在一组指定终止收益分配下计算组合价值，供绘图使用。


# %%
def calculate_portfolio_value_single(
    daily_info: list,
    dates: list,
    terminal_returns: dict[str, float],
    start_value: float = 100.0,
) -> pl.DataFrame:
    """在单一终止收益分配下计算组合价值，供绘图使用。"""
    portfolio_values = [start_value]
    n_stocks = [0]  # 保留列，随后按相同长度填充

    for day_info in daily_info:
        day_return = day_info["base_return"]
        for symbol, weight in day_info["delistings"]:
            day_return += weight * terminal_returns.get(symbol, 0.0)
        portfolio_values.append(portfolio_values[-1] * (1 + day_return))
        n_stocks.append(0)

    return pl.DataFrame(
        {
            "timestamp": dates,
            "portfolio_value": portfolio_values[: len(dates)],
            "n_stocks": n_stocks[: len(dates)],
        }
    )


# %% [markdown]
# ## 4. 设置分析区间
#
# 使用数据中可用的最长合适窗口进行分析。


# %%
# 根据数据推导分析区间，以兼容缩减数据的测试环境；辅助函数同时处理 Polars 的
# datetime 与 date 类型
def to_date(val):
    return val.date() if hasattr(val, "timestamp") else val


data_start = to_date(wiki["timestamp"].min())
data_end = to_date(wiki["timestamp"].max())

# 若数据允许则使用 2010—2017 年，否则使用实际可用区间
START_DATE = max(date(2010, 1, 1), data_start)
END_DATE = min(date(2017, 12, 31), data_end)

print(f"Analysis period: {START_DATE} to {END_DATE}")

# 筛选分析区间
period_data = wiki.filter(
    (pl.col("timestamp").dt.date() >= START_DATE) & (pl.col("timestamp").dt.date() <= END_DATE)
)

# 识别分析期开始时已经活跃的股票
period_lifespans = period_data.group_by("symbol").agg(
    [
        pl.col("timestamp").min().alias("first_date"),
        pl.col("timestamp").max().alias("last_date"),
    ]
)

# 首月内有交易记录的股票视为期初股票池
first_month_end = START_DATE + timedelta(days=30)
stocks_at_start = period_lifespans.filter(pl.col("first_date").dt.date() <= first_month_end)[
    "symbol"
].to_list()

print(f"Stocks active at start: {len(stocks_at_start):,}")

# 只保留期初股票池
period_data = period_data.filter(pl.col("symbol").is_in(stocks_at_start))

# %%
# 区分分析期内退市股票与幸存股票
period_lifespans = period_data.group_by("symbol").agg(
    [pl.col("timestamp").max().alias("last_date")]
)

end_threshold = END_DATE - timedelta(days=15)  # 为节假日休市预留缓冲
delisted_during = period_lifespans.filter(pl.col("last_date").dt.date() < end_threshold)
survivors_during = period_lifespans.filter(pl.col("last_date").dt.date() >= end_threshold)

print(f"Delisted during {START_DATE}-{END_DATE}: {delisted_during.height}")
print(f"Survived through {END_DATE}: {survivors_during.height}")
if len(stocks_at_start) > 0:
    print(f"Delisting rate: {delisted_during.height / len(stocks_at_start) * 100:.1f}%")
else:
    print("Warning: No stocks found in the analysis period")

# %% [markdown]
# ## 5. 计算收益：有偏组合与无偏组合
#
# 比较两种等权组合收益：
# - **有偏组合**：只包含幸存股票，这是许多回测采用的做法；
# - **无偏组合**：包含全部股票，并对退市股票加入终止收益假设。

# %%
# 构造后续使用的股票列表
survivor_symbols = survivors_during["symbol"].to_list()
delisted_symbols = delisted_during["symbol"].to_list()

# 记录最后交易日，避免把临时停牌误判为退市。
last_dates = {row["symbol"]: row["last_date"] for row in delisted_during.iter_rows(named=True)}

# %%
# 一次性预计算逐日组合结构
t0 = time.time()
daily_info, dates, returns_data = precompute_portfolio_structure(
    period_data, delisted_symbols, last_dates
)
print(f"Precompute time: {time.time() - t0:.2f}s")

biased_return = calculate_biased_portfolio(returns_data, survivor_symbols)
print(f"Biased portfolio (survivors only): {biased_return:+.1f}%")

# 仅幸存股票组合的价值路径，供绘图使用
survivor_values = [100.0]
survivor_returns = returns_data.filter(pl.col("symbol").is_in(survivor_symbols))
for d in dates[1:]:
    day_rets = survivor_returns.filter(pl.col("timestamp") == d)["daily_return"]
    if len(day_rets) > 0:
        survivor_values.append(survivor_values[-1] * (1 + day_rets.mean()))
    else:
        survivor_values.append(survivor_values[-1])
biased_portfolio = pl.DataFrame(
    {
        "timestamp": dates,
        "portfolio_value": survivor_values[: len(dates)],
        "n_stocks": [0] * len(dates),
    }
)

# %%
# 对退市结果执行 Monte Carlo；只改变终止收益
t0 = time.time()
scenario_results = run_monte_carlo_efficient(
    daily_info=daily_info,
    dates=dates,
    delisted_symbols=delisted_symbols,
    biased_return=biased_return,
    scenarios=SCENARIOS,
    n_sims=N_SIMS,
)
print(f"Monte Carlo time: {time.time() - t0:.2f}s for {N_SIMS * len(SCENARIOS)} simulations")

# 使用预期终止收益，构造各情景的代表性组合路径
for scenario_name, params in SCENARIOS.items():
    expected_terminal = (
        params["cause_share"] * params["cause_return"]
        + params["acquisition_share"] * params["acquisition_return"]
        + params["other_share"] * params["other_return"]
    )
    terminal_returns = {t: expected_terminal for t in delisted_symbols}
    scenario_results[scenario_name]["portfolio"] = calculate_portfolio_value_single(
        daily_info, dates, terminal_returns
    )

bias_summary = pl.DataFrame(
    [
        {
            "scenario": s,
            "expected_cause": r["expected_cause"],
            "expected_acquisition": r["expected_acquisition"],
            "expected_other": r["expected_other"],
            "bias_median_pp": round(r["bias_median"], 2),
            "bias_p10_pp": round(r["bias_p10"], 2),
            "bias_p90_pp": round(r["bias_p90"], 2),
        }
        for s, r in scenario_results.items()
    ]
)
bias_summary

# %% [markdown]
# ## 6. 偏差交互式可视化

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=biased_portfolio["timestamp"].to_list(),
        y=biased_portfolio["portfolio_value"].to_list(),
        mode="lines",
        name=f"Biased (survivors): {biased_return:+.1f}%",
        line=dict(color="darkred", width=2.5),
    )
)

colors = {"Empirical 2010-2020": "blue", "Bull Market": "green", "Stress Period": "purple"}
for scenario_name, results in scenario_results.items():
    portfolio = results["portfolio"]
    median_bias = results["bias_median"]
    p10, p90 = results["bias_p10"], results["bias_p90"]
    fig.add_trace(
        go.Scatter(
            x=portfolio["timestamp"].to_list(),
            y=portfolio["portfolio_value"].to_list(),
            mode="lines",
            name=f"{scenario_name}: {median_bias:+.1f} pp [{p10:+.0f}, {p90:+.0f}]",
            line=dict(color=colors[scenario_name], width=1.8, dash="dash"),
        )
    )

fig.add_hline(y=100, line_dash="dot", line_color="gray")
fig.update_layout(
    title=f"Survivorship Bias ({START_DATE.year}-{END_DATE.year}) | {N_SIMS} Monte Carlo Simulations",
    xaxis_title="Date",
    yaxis_title="Portfolio Value ($100 initial)",
    legend=dict(x=0.02, y=0.98),
    height=500,
)
fig.show()

# %% [markdown]
# ## 7. 双面板静态图（书中图 2.2 候选）
#
# 左图：对数坐标组合价值路径，并对偏差区间着色。
# 右图：偏差中位数柱状图，并显示 10% 至 90% 分位误差线。

# %%
COLORS = {
    "biased": "#8B0000",
    "empirical": "#1E3A5F",
    "bull": "#4A7C59",
    "stress": "#2F4F4F",
    "fill": "#E8DCC4",
}
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左图：组合价值路径
ax1 = axes[0]
empirical_portfolio = scenario_results["Empirical 2010-2020"]["portfolio"]

biased_aligned = biased_portfolio.join(
    empirical_portfolio.select(["timestamp"]), on="timestamp", how="inner"
).sort("timestamp")
biased_dates = biased_aligned["timestamp"].to_list()
biased_values = biased_aligned["portfolio_value"].to_list()

ax1.plot(
    biased_dates,
    biased_values,
    color=COLORS["biased"],
    linewidth=2.5,
    label=f"Biased (survivors): {biased_return:+.1f}%",
)

scenario_colors = {
    "Empirical 2010-2020": COLORS["empirical"],
    "Bull Market": COLORS["bull"],
    "Stress Period": COLORS["stress"],
}
for scenario_name, results in scenario_results.items():
    portfolio = results["portfolio"]
    aligned = portfolio.join(
        biased_aligned.select(["timestamp"]), on="timestamp", how="inner"
    ).sort("timestamp")
    ax1.plot(
        aligned["timestamp"].to_list(),
        aligned["portfolio_value"].to_list(),
        color=scenario_colors.get(scenario_name, "gray"),
        linewidth=1.8,
        linestyle="--",
        label=f"{scenario_name}: bias {results['bias_median']:+.1f} pp",
    )

empirical_aligned = empirical_portfolio.join(
    biased_aligned.select(["timestamp"]), on="timestamp", how="inner"
).sort("timestamp")
ax1.fill_between(
    biased_dates,
    biased_values,
    empirical_aligned["portfolio_value"].to_list(),
    alpha=0.3,
    color=COLORS["fill"],
    label="_nolegend_",
)
ax1.axhline(y=100, color="gray", linestyle=":", alpha=0.5)
ax1.set_xlabel("Date", fontsize=11)
ax1.set_ylabel("Portfolio Value ($100 initial, log scale)", fontsize=11)
ax1.set_title("Equal-Weight Portfolio: Biased vs Unbiased", fontsize=12, fontweight="bold")
ax1.legend(loc="upper left", fontsize=9)
ax1.set_yscale("log")
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:.0f}"))

empirical_results = scenario_results["Empirical 2010-2020"]
idx = -50
empirical_val = empirical_aligned["portfolio_value"][idx]
biased_val = biased_values[idx]
ax1.annotate(
    f"Bias: {empirical_results['bias_median']:.0f} pp\n"
    f"[{empirical_results['bias_p10']:.0f}, {empirical_results['bias_p90']:.0f}]",
    xy=(biased_dates[idx], (biased_val + empirical_val) / 2),
    fontsize=10,
    color=COLORS["empirical"],
    fontweight="bold",
)

# 右图：偏差分布柱状图
ax2 = axes[1]
scenarios_list = list(scenario_results.keys())
median_biases = [scenario_results[s]["bias_median"] for s in scenarios_list]
p10_biases = [scenario_results[s]["bias_p10"] for s in scenarios_list]
p90_biases = [scenario_results[s]["bias_p90"] for s in scenarios_list]

lower_errors = [median_biases[i] - p10_biases[i] for i in range(len(scenarios_list))]
upper_errors = [p90_biases[i] - median_biases[i] for i in range(len(scenarios_list))]
x = np.arange(len(scenarios_list))
bar_colors = [COLORS["empirical"], COLORS["bull"], COLORS["stress"]]

ax2.bar(x, median_biases, color=bar_colors, alpha=0.8, edgecolor="black", linewidth=1.2)
ax2.errorbar(
    x,
    median_biases,
    yerr=[lower_errors, upper_errors],
    fmt="none",
    color="black",
    capsize=8,
    capthick=2,
    linewidth=2,
)
for i, (median, p10, p90) in enumerate(zip(median_biases, p10_biases, p90_biases, strict=False)):
    ax2.annotate(
        f"{median:+.0f} pp\n[{p10:+.0f}, {p90:+.0f}]",
        xy=(i, p90 + 3),
        ha="center",
        fontsize=10,
        fontweight="bold",
    )
ax2.axhline(y=0, color="black", linewidth=0.8)
ax2.set_xlabel("Delisting Outcome Scenario", fontsize=11)
ax2.set_ylabel("Survivorship Bias (percentage points)", fontsize=11)
ax2.set_title(f"Bias Magnitude ({N_SIMS} Monte Carlo Simulations)", fontsize=12, fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(scenarios_list)

assumption_text = (
    f"US Equities {START_DATE.year}-{END_DATE.year}\n"
    f"N = {len(stocks_at_start):,} stocks\n"
    f"Delisted: {len(delisted_symbols)} "
    f"({len(delisted_symbols) / len(stocks_at_start) * 100:.1f}%)\n"
    f"Bars: median | Whiskers: 10-90%"
)
ax2.text(
    0.02,
    0.98,
    assumption_text,
    transform=ax2.transAxes,
    fontsize=9,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
)

plt.suptitle(
    "Survivors Underperform the Unbiased Panel (2010–2017, M&A-Heavy Delistings)",
    fontsize=14,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.show()

# %%
# 保存图 2.2 数据，供图书脚本读取（Hard Rule 15）。
import pickle as _pickle

from utils.paths import get_chapter_dir as _get_chapter_dir

_ARTIFACTS_DIR = _get_chapter_dir(2) / "output" / "book_figure_artifacts"
_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

_fig22_payload = {
    "biased_dates": biased_dates,
    "biased_values": biased_values,
    "biased_return": float(biased_return),
    "scenarios": {
        name: {
            "portfolio_timestamps": results["portfolio"]
            .join(biased_aligned.select(["timestamp"]), on="timestamp", how="inner")
            .sort("timestamp")["timestamp"]
            .to_list(),
            "portfolio_values": results["portfolio"]
            .join(biased_aligned.select(["timestamp"]), on="timestamp", how="inner")
            .sort("timestamp")["portfolio_value"]
            .to_list(),
            "bias_median": float(results["bias_median"]),
            "bias_p10": float(results["bias_p10"]),
            "bias_p90": float(results["bias_p90"]),
        }
        for name, results in scenario_results.items()
    },
    "metadata": {
        "n_sims": int(N_SIMS),
        "start_year": int(START_DATE.year),
        "end_year": int(END_DATE.year),
        "n_stocks_at_start": int(len(stocks_at_start)),
        "n_delisted": int(len(delisted_symbols)),
        "delisted_pct": float(len(delisted_symbols) / len(stocks_at_start) * 100),
        "seed": int(SEED),
    },
}
with open(_ARTIFACTS_DIR / "figure_2_2_survivorship_bias.pkl", "wb") as _f:
    _pickle.dump(_fig22_payload, _f)
print(
    f"Persisted figure_2_2_survivorship_bias.pkl "
    f"({len(_fig22_payload['biased_dates'])} timestamps, {len(_fig22_payload['scenarios'])} scenarios)"
)

# %% [markdown]
# ## 8. 分析退市股票
#
# 退市股票在退出前的表现如何？

# %%
# 计算退市股票终止事件前的收益
sample_size = min(100, len(delisted_symbols))
sample_symbols = sorted(delisted_symbols)[:sample_size]

delisted_returns = []
for symbol in sample_symbols:
    stock_data = wiki.filter(
        (pl.col("symbol") == symbol) & (pl.col("timestamp").dt.date() >= START_DATE)
    ).sort("timestamp")

    if len(stock_data) > 1:
        first_price = stock_data["adj_close"][0]
        last_price = stock_data["adj_close"][-1]
        total_return = (last_price / first_price - 1) * 100

        delisted_returns.append(
            {
                "symbol": symbol,
                "total_return": total_return,
                "last_date": stock_data["timestamp"][-1],
            }
        )

delisted_df = pl.DataFrame(delisted_returns)
mean_ret = float(delisted_df["total_return"].mean())
median_ret = float(delisted_df["total_return"].median())
negative = delisted_df.filter(pl.col("total_return") < 0).height
print(
    f"Sampled {len(delisted_df)} delisted stocks · pre-terminal returns: "
    f"mean {mean_ret:.1f}%, median {median_ret:.1f}%, negative {negative} "
    f"({negative / len(delisted_df) * 100:.0f}%)"
)

# %%
fig = px.histogram(
    delisted_df.to_pandas(),
    x="total_return",
    nbins=50,
    title=f"Returns of Delisted Stocks Before Delisting ({START_DATE.year}-{END_DATE.year})",
    labels={"total_return": "Total Return (%)"},
)
fig.add_vline(x=0, line_dash="dash", line_color="red")
fig.add_vline(
    x=mean_ret,
    line_dash="dash",
    line_color="blue",
    annotation_text=f"Mean: {mean_ret:.0f}%",
)
fig.show()

# %% [markdown]
# ## 9. 检查数据中的生存者偏差
#
# 如何检查数据集是否可能存在生存者偏差：


# %%
def check_survivorship_bias(data: pl.DataFrame, symbol_col: str, date_col: str) -> dict:
    """
    检查数据集是否存在生存者偏差迹象。

    返回包含偏差指标的字典。
    """
    lifespans = data.group_by(symbol_col).agg(
        [
            pl.col(date_col).min().alias("first_date"),
            pl.col(date_col).max().alias("last_date"),
        ]
    )

    # 检查 1：所有股票是否在同一天结束；若是，则较可疑
    end_dates = lifespans["last_date"].n_unique()
    all_same_end = end_dates < 10

    # 检查 2：退市率
    latest_date = lifespans["last_date"].max()
    early_ends = lifespans.filter(pl.col("last_date") < latest_date).height
    delisting_rate = early_ends / lifespans.height

    return {
        "total_stocks": lifespans.height,
        "unique_end_dates": end_dates,
        "all_same_end_date": all_same_end,
        "early_ending_stocks": early_ends,
        "delisting_rate": delisting_rate,
        "likely_biased": all_same_end or delisting_rate < 0.05,
    }


bias_check = check_survivorship_bias(wiki, "symbol", "timestamp")
bias_check

# %% [markdown]
# ## 10. 股票池完整性检查
#
# 不存在生存者偏差意味着数据包含退市股票，但还必须考虑**新上市股票**。一个数据集可能
# 收录全部退市记录，却遗漏 IPO 和新进入者。
#
# 该检查回答：数据集是否会随时间加入新股票，还是覆盖范围已经冻结？
#
# **背景：美国股票市场规模有多大？**
#
# | 时期 | 上市公司数量 | 来源 |
# |--------|-----------------|--------|
# | 1996 年峰值 | 约 8,090 | World Bank |
# | 2010-2018 | ~4,000-5,000 | World Bank |
# | 2024 | ~4,010 | World Bank |
#
# Wiki Prices 有 3,199 个代码，约占美国市场的 **65% 至 80%**。这表明它只是一个子集，
# 可能偏向规模更大、流动性更好的股票，而不是完整覆盖。


# %% [markdown]
# ### 识别覆盖问题
#
# 检查年度流入与流出，判断覆盖是否冻结或衰减。


# %%
def _detect_coverage_issues(
    annual_flows: pl.DataFrame,
    total_symbols: int,
    expected_market_size: int,
    expected_ipo_rate: tuple[int, int],
) -> tuple[list, int, bool]:
    """根据年度上市流量识别覆盖率警告。"""
    warnings = []
    min_year, max_year = annual_flows["year"].min(), annual_flows["year"].max()

    years_with_zero = annual_flows.filter(pl.col("new_listings") == 0).height
    if years_with_zero > 2:
        warnings.append(f"{years_with_zero} years with zero new listings")

    # 最近三年的覆盖冻结
    recent_new = annual_flows.filter(pl.col("year") >= max_year - 2)["new_listings"].sum()
    coverage_frozen = recent_new < 50
    if coverage_frozen:
        warnings.append(f"Coverage appears frozen: only {recent_new} new listings in final 3 years")
    elif recent_new < 150:
        warnings.append(
            f"Coverage slowing: only {recent_new} new listings in final 3 years (expected 300+)"
        )

    # 新上市率低于预期；排除首尾年份
    middle_years = annual_flows.filter((pl.col("year") > min_year) & (pl.col("year") < max_year))
    if len(middle_years) > 0:
        avg_new = middle_years["new_listings"].mean()
        if avg_new < expected_ipo_rate[0]:
            warnings.append(
                f"Avg new listings ({avg_new:.0f}/year) below expected range "
                f"({expected_ipo_rate[0]}-{expected_ipo_rate[1]})"
            )

    # 净变化持续为负
    negative_years = annual_flows.filter(pl.col("net_change") < -100).height
    if negative_years > 3:
        warnings.append(
            f"{negative_years} years with net decline >100 stocks (may indicate coverage decay)"
        )

    coverage_ratio = total_symbols / expected_market_size
    if coverage_ratio < 0.5:
        warnings.append(
            f"Coverage ratio ({coverage_ratio:.0%}) suggests dataset is a subset, not comprehensive"
        )

    return warnings, years_with_zero, coverage_frozen


# %% [markdown]
# ### 计算年度流量
#
# 统计每年新上市与退市数量，再检查覆盖问题。


# %%
def check_universe_completeness(
    data: pl.DataFrame,
    symbol_col: str,
    date_col: str,
    expected_market_size: int = 4500,
    expected_ipo_rate: tuple[int, int] = (100, 400),
) -> dict:
    """检查数据集是否持续加入新上市股票，或覆盖已经冻结。"""
    lifespans = (
        data.group_by(symbol_col)
        .agg(
            [pl.col(date_col).min().alias("first_date"), pl.col(date_col).max().alias("last_date")]
        )
        .with_columns(
            [
                pl.col("first_date").dt.year().alias("first_year"),
                pl.col("last_date").dt.year().alias("last_year"),
            ]
        )
    )

    min_year, max_year = lifespans["first_year"].min(), lifespans["last_year"].max()

    new_by_year = (
        lifespans.group_by("first_year")
        .agg(pl.len().alias("new_listings"))
        .sort("first_year")
        .rename({"first_year": "year"})
    )
    delisted = lifespans.filter(pl.col("last_year") < max_year)
    delistings_by_year = (
        delisted.group_by("last_year")
        .agg(pl.len().alias("delistings"))
        .sort("last_year")
        .rename({"last_year": "year"})
    )

    all_years = pl.DataFrame({"year": list(range(min_year, max_year + 1))})
    annual_flows = (
        all_years.join(new_by_year, on="year", how="left")
        .join(delistings_by_year, on="year", how="left")
        .with_columns(
            [
                pl.col("new_listings").fill_null(0).cast(pl.Int64),
                pl.col("delistings").fill_null(0).cast(pl.Int64),
            ]
        )
        .with_columns([(pl.col("new_listings") - pl.col("delistings")).alias("net_change")])
        .sort("year")
    )

    # 累计股票数量
    first_year_starts = lifespans.filter(pl.col("first_year") == min_year).height
    cumulative = [first_year_starts]
    for i in range(1, len(annual_flows)):
        cumulative.append(cumulative[-1] + annual_flows["net_change"][i])
    annual_flows = annual_flows.with_columns(
        pl.Series("cumulative_count", cumulative).cast(pl.Int64)
    )

    total_symbols = lifespans.height
    coverage_ratio = total_symbols / expected_market_size
    warnings, years_with_zero, coverage_frozen = _detect_coverage_issues(
        annual_flows, total_symbols, expected_market_size, expected_ipo_rate
    )

    middle_years = annual_flows.filter((pl.col("year") > min_year) & (pl.col("year") < max_year))
    return {
        "annual_flows": annual_flows,
        "total_symbols": total_symbols,
        "expected_market_size": expected_market_size,
        "coverage_ratio": coverage_ratio,
        "years_with_zero_new": years_with_zero,
        "coverage_frozen": coverage_frozen,
        "avg_new_listings": middle_years["new_listings"].mean() if len(middle_years) > 0 else 0,
        "avg_delistings": middle_years["delistings"].mean() if len(middle_years) > 0 else 0,
        "warnings": warnings,
    }


# %%
# 对美国股票数据执行完整性检查
completeness = check_universe_completeness(
    wiki,
    symbol_col="symbol",
    date_col="timestamp",
    expected_market_size=4500,  # 2010—2018 年美国市场近似规模
    expected_ipo_rate=(100, 400),  # 美国 IPO 数量典型范围
)

print(
    f"Wiki Prices: {completeness['total_symbols']:,} symbols vs "
    f"~{completeness['expected_market_size']:,} expected; "
    f"coverage ratio {completeness['coverage_ratio']:.1%}; "
    f"avg new listings {completeness['avg_new_listings']:.0f}/yr, "
    f"delistings {completeness['avg_delistings']:.0f}/yr; "
    f"years with zero new listings: {completeness['years_with_zero_new']}; "
    f"frozen={completeness['coverage_frozen']}"
)
for w in completeness["warnings"]:
    print(f"  WARNING: {w}")

# %%
# 2000 年以后的年度股票池流量
completeness["annual_flows"].filter(pl.col("year") >= 2000)

# %%
# 股票池规模随时间变化
annual = completeness["annual_flows"]
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=annual["year"].to_list(),
        y=annual["cumulative_count"].to_list(),
        mode="lines+markers",
        name="Total Stocks",
        line=dict(color="#1E3A5F", width=2),
    )
)
fig.add_hline(
    y=completeness["expected_market_size"],
    line_dash="dash",
    line_color="gray",
    annotation_text=f"Expected market (~{completeness['expected_market_size']:,})",
)
fig.update_layout(
    title="Wiki Prices: Universe Size Over Time",
    xaxis_title="Year",
    yaxis_title="Number of Stocks",
    height=400,
)
fig.show()

# %%
# 年度新上市与退市数量
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=annual["year"].to_list(),
        y=annual["new_listings"].to_list(),
        name="New Listings",
        marker_color="#4A7C59",
    )
)
fig.add_trace(
    go.Bar(
        x=annual["year"].to_list(),
        y=[-x for x in annual["delistings"].to_list()],
        name="Delistings",
        marker_color="#8B0000",
    )
)
fig.add_hline(y=100, line_dash="dot", line_color="green", opacity=0.5)
fig.add_hline(y=400, line_dash="dot", line_color="green", opacity=0.5)
fig.add_annotation(
    x=int(annual["year"].max()),
    y=250,
    text="Expected IPO range",
    showarrow=False,
    font=dict(size=10, color="green"),
)
fig.update_layout(
    title="Wiki Prices: Annual New Listings vs Delistings",
    xaxis_title="Year",
    yaxis_title="Count (negative = delistings)",
    barmode="relative",
    height=400,
)
fig.show()

# %% [markdown]
# ### 结果解读：Wiki Prices 覆盖范围
#
# Wiki Prices（Quandl WIKI）数据集存在以下已知局限：
#
# 1. **只是子集，并非完整市场**：约 3,200 只股票，而美国市场约有 4,500 只，覆盖率约 71%；
# 2. **众包数据**：由社区贡献，重点覆盖流动性较好的股票；
# 3. **2018 年 3 月冻结**：Quandl 停止维护后不再有新数据；
# 4. **覆盖衰减明显**：2014 年以后新上市股票数量大幅下降。
#
# **用于生存者偏差分析**：该数据仍有价值，因为它包含退市股票。
#
# **用于股票池研究**：必须认识到它只是子集。若需要完整覆盖，应考虑 CRSP、Compustat，
# 或提供明确股票池定义的商业数据。

# %% [markdown]
# ## 要点
#
# 以下结果概括了 1962—2018 年 Wiki/Quandl 美国股票面板在 2010—2017 年分析窗口中的
# 生存者偏差。
#
# ### 定量结果
# - **股票池**：共 3,199 个不同代码；2,422 只，即 75.7%，持续到 2018-03-27；
#   777 只，即 24.3%，更早离开面板。在 2010—2017 年窗口中，期初约 3,000 只股票中
#   约有 575 只退市。
# - 在本例所有情景中，**幸存股票组合都*跑输***。Monte Carlo 偏差定义为“仅幸存股票
#   组合 − 无偏组合”：2010—2020 经验情景为 **−92 个百分点**，牛市情景为 **−109 个百分点**，
#   压力期情景为 **−63 个百分点**。即使在困境占比较高的情景中，无偏组合仍更好，因为
#   M&A 溢价项，即 53% 退市 × +15%，加上等权再平衡收益，超过了约 30% Cause 失败的损失。
# - **Monte Carlo 每情景 1,000 次模拟**得到较窄的分位区间，各中位数附近约 ±3 个百分点。
#   原因是数百只股票的终止收益抽样相互独立。相比抽样不确定性，偏差对*退市结果占比假设*
#   更敏感。
# - **退市前收益**：100 只样本的平均收益为 +117%，中位数为 +77%，只有 29% 为负。
#   该面板中多数 2018 年以前退市的股票在退出前仍处于上涨轨迹，它们主要是 M&A 标的，
#   而不是困境失败公司。因此，排除这些股票反而会*压低*仅幸存股票组合的收益。
# - **股票池完整性**：Wiki Prices 覆盖预期美国市场的 71.1%；有 10 年没有新增上市股票，
#   最后三年只新增 24 个代码。2014—2018 年间覆盖已经*冻结*，早于 Quandl 在 2018 年 3 月
#   停止维护该数据集。
#
# ### 实务含义
# - **偏差方向不能预设**：不能假定生存者偏差必然抬高收益。在这个 M&A 占比较高的面板中，
#   幸存股票组合在所有情景下都跑输真实股票池，因为它遗漏了带收购溢价的退出。必须对退市
#   结果构成建模，不能只依据“发生了退市”这一表面事实。
# - **无生存者偏差不等于完整覆盖**：数据集可以包含全部退市股票，同时冻结新上市覆盖，
#   Wiki Prices 正是如此。需要数十年连续 IPO 跟踪时，应使用 CRSP、Compustat，或具有
#   明确股票池定义的商业数据。
# - **必须对终止收益建模**：把全部退市股票的终止收益设为 0%，并不代表无偏，只是不现实。
#
# **下一步**：`16_provider_comparison` 将从单一数据集内部偏差转向跨供应商的多源拼接，
# 处理股票池与覆盖定义不一致的问题。
