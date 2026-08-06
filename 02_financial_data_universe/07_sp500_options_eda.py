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
# # S&P 500 期权数据分析
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
#
# 对 AlgoSeek S&P 500 期权数据集的 2020 年八标的 EDA 子集进行分析，包括期权链结构、
# 隐含波动率曲面、数据质量，以及为后续期权案例研究提供动机的初步预测信息检验。
#
# ## 学习目标
#
# - 读取期权链，定位行权价、到期日及 call/put 配对。
# - 构造并可视化隐含波动率微笑、期限结构和波动率曲面。
# - 使用 IV 收敛状态与 Greeks 有效性条件清洗期权数据。
# - 在横截面上量化 IV 变化与未来收益率的基准关系。
#
# ## 对应章节
#
# 第 2 章 §2.2“各资产类别的市场数据版图”中的衍生品部分。
#
# ## 前置知识与数据
#
# - 熟悉股票日频 OHLC 数据，见 `01_us_equities_eda`。
# - `$ML4T_DATA_PATH/sp500_options/` 中已有 AlgoSeek S&P 500 期权 EDA Parquet，
#   包含八个代表性标的：AAPL、AMZN、BA、GOOGL、JPM、KO、MSFT、XOM。
# - 已有覆盖同一 2020 年窗口的 S&P 500 成分股日频 bar Parquet。
#
# 本例使用的 loader：
#
# | 数据集 | Loader | 覆盖范围 |
# |---------|--------|----------|
# | S&P 500 期权 EDA 子集 | `load_sp500_options_eda()` | 2020 年，8 个标的 |
# | S&P 500 成分股日频价格 | `load_sp500_daily_bars()` | 2020 年，同一组 8 个标的 |

# %%
"""S&P 500 期权分析：期权链结构、波动率曲面与数据质量。"""

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_sp500_daily_bars, load_sp500_options_eda

# %% tags=["parameters"]
DAILY_START_DATE = "2020-01-01"

# %% [markdown]
# ## 1. 面向 ML 研究者的期权基础
#
# 在检查数据前，先明确期权数据与现货数据的主要区别，以及两者如何互补。
#
# ### 1.1 什么是期权
#
# 期权是一种**衍生品合约**，赋予持有人在指定日期（到期日）前以指定价格（行权价）
# 买入或卖出标的资产的权利，但不承担必须执行的义务。
#
# | 类型 | 权利 | 获利条件 |
# |------|-------|-----------------|
# | **Call** | 按行权价买入 | 标的价格高于行权价 |
# | **Put** | 按行权价卖出 | 标的价格低于行权价 |
#
# ### 1.2 期权数据对 ML 研究的价值
#
# 期权价格包含现货价格没有直接给出的**前瞻信息**：
#
# 1. **隐含波动率（IV）**：市场对未来波动率的预期；
# 2. **IV Skew**：下行保护与上行敞口的相对需求；
# 3. **期限结构**：预期如何随时间尺度变化；
# 4. **Greeks**：量化风险敞口的敏感度指标。
#
# 这些信息可用于预测：
# - 未来已实现波动率；
# - 通过订单流或持仓反映的标的价格变动；
# - 通过 skew 反映的尾部风险事件。
#
# ### 1.3 价内、平值与价外
#
# Moneyness 描述期权行权价与当前现货价格之间的关系：
#
# | Moneyness | Call（行权价与现货价） | Put（行权价与现货价） | 特征 |
# |-----------|----------------------|---------------------|-----------------|
# | **ITM**（价内） | 行权价 < 现货价 | 行权价 > 现货价 | 具有内在价值 |
# | **ATM**（平值） | 行权价 ≈ 现货价 | 行权价 ≈ 现货价 | 时间价值通常最高 |
# | **OTM**（价外） | 行权价 > 现货价 | 行权价 < 现货价 | 只有时间价值 |
#
# 通常用**行权价 / 现货价**或其对数表示 moneyness：
# - Moneyness = 1.0：ATM；
# - Moneyness < 1.0：ITM call / OTM put；
# - Moneyness > 1.0：OTM call / ITM put。
#
# ### 1.4 期权价值构成
#
# 期权价格可拆分为内在价值，即立即行权的收益，以及反映选择权价值的剩余时间价值：
#
# $$\text{Price} = \text{Intrinsic} + \text{Time}$$
#
# $$\text{Intrinsic}_{\text{call}} = \max(0,\; S - K), \qquad \text{Intrinsic}_{\text{put}} = \max(0,\; K - S)$$
#
# $$\text{Time} = \text{Price} - \text{Intrinsic}$$
#
# 时间价值取决于：
# - 距离到期的剩余时间；
# - 预期波动率，即 IV；
# - 利率与分红。

# %% [markdown]
# ## 2. 数据集概览
#
# ### 2.1 数据 schema
#
# | 字段 | 类型 | 含义 |
# |-------|------|-------------|
# | **标识字段** | | |
# | `timestamp` | Date | 交易日期，即日终快照的观测日期 |
# | `symbol` | String | 标的代码，例如 AAPL、MSFT |
# | `expiration` | Date | 期权到期日 |
# | `strike` | Float64 | 以美元计价的行权价 |
# | `call_put` | String | `C` 表示 call，`P` 表示 put |
# | **价格字段** | | |
# | `bid` | Float64 | 收盘时最优买价 |
# | `ask` | Float64 | 收盘时最优卖价 |
# | `mid_price` | Float64 | 中间价，即 (bid + ask) / 2 |
# | `underlying_price` | Float64 | 标的股票收盘价 |
# | **时间字段** | | |
# | `days_to_maturity` | Int32 | 距到期日的日历天数 |
# | **Greeks** | | |
# | `delta` | Float64 | ∂V/∂S，期权价格对标的价格的敏感度 |
# | `gamma` | Float64 | ∂²V/∂S²，Delta 对标的价格的敏感度 |
# | `theta` | Float64 | ∂V/∂t，时间衰减，单位为美元/日，通常为负 |
# | `vega` | Float64 | ∂V/∂σ，期权价格对波动率的敏感度 |
# | `rho` | Float64 | ∂V/∂r，期权价格对利率的敏感度 |
# | **波动率字段** | | |
# | `implied_vol` | Float64 | Black-Scholes 隐含波动率 |
# | `iv_convergence` | String | IV 求解器状态，也是质量指标 |
#
# ### 2.2 IV 收敛状态码
#
# `iv_convergence` 字段反映 IV 计算质量：
#
# | 状态码 | 含义 | 分析中的处理 |
# |------|---------|-----------------|
# | `Converged` | IV 求解器正常收敛 | [OK] 质量最高 |
# | `SmallBid_FlatExtrapol` | 买价很小，IV 由外推得到 | [WARN] 谨慎使用 |
# | `IntrVal_FlatExtrapol` | 深度 ITM，IV 由外推得到 | [WARN] 谨慎使用 |
# | `IntrVal_PutCallPair` | 根据 put-call parity 得到 IV | [OK] 通常较可靠 |
# | `Failed` | IV 求解器未收敛 | [FAIL] 从分析中排除 |
#
# **建议做法**：正式分析时筛选 `iv_convergence == "Converged"`。

# %%
options = load_sp500_options_eda(
    start_date="2020-01-01",
    end_date="2020-12-31",
    include_greeks=True,
)

print("=== S&P 500 Options Dataset ===")
print(f"Total rows: {len(options):,}")
print(f"Columns: {len(options.columns)}")
print(f"Date range: {options['timestamp'].min()} to {options['timestamp'].max()}")
print(f"Underlyings: {sorted(options['symbol'].unique().to_list())}")

# %%
daily = load_sp500_daily_bars(
    symbols=sorted(options["symbol"].unique().to_list()),
    start_date=DAILY_START_DATE,
    end_date="2020-12-31",
)

print("\n=== S&P 500 Daily Prices ===")
print(f"Total rows: {len(daily):,}")
print(f"Symbols: {daily['symbol'].n_unique()}")
print(f"Date range: {daily['timestamp'].min()} to {daily['timestamp'].max()}")

# %%
# 快速查看 schema
print("\n=== Options Schema ===")
options.head(3)

# %% [markdown]
# ## 3. 期权链结构
#
# **期权链**是某一标的在某个交易日全部可交易期权的集合，包含多个维度：
# - **行权价**：围绕当前现货价分布的多个价格水平；
# - **到期日**：从数日到数年不等的多个日期；
# - **类型**：每个行权价和到期日对应的 call 与 put。
#
# 因而形成 `(strike × expiration × call_put)` 三维网格。

# %%
# 按标的和日期统计期权数量，衡量期权链密度
options_per_symbol = options.group_by(["timestamp", "symbol"]).agg(
    [
        pl.len().alias("n_options"),
        (pl.col("call_put") == "C").sum().alias("n_calls"),
        (pl.col("call_put") == "P").sum().alias("n_puts"),
        pl.col("strike").n_unique().alias("n_strikes"),
        pl.col("expiration").n_unique().alias("n_expirations"),
    ]
)

print("=== Option Chain Density (per symbol per day) ===")
options_per_symbol.select(["n_options", "n_strikes", "n_expirations"]).describe()

# %%
# 可视化期权链规模分布
fig = px.histogram(
    options_per_symbol.to_pandas(),
    x="n_options",
    nbins=50,
    title="Option Chain Size Distribution",
    labels={"n_options": "Number of Options per Symbol/Day", "count": "Frequency"},
)
median_options = float(options_per_symbol["n_options"].median())
fig.add_vline(x=median_options, line_dash="dash", line_color="red")
fig.add_annotation(x=median_options, y=0.95, yref="paper", text="Median", showarrow=False)
fig.update_layout(showlegend=False)
fig.show()

# %% [markdown]
# ### 3.1 单标的示例：AAPL
#
# 检查一条完整期权链，以理解数据结构。

# %%
# 指定日期的 AAPL 期权链
sample_date = options["timestamp"].max()
aapl_day = options.filter((pl.col("symbol") == "AAPL") & (pl.col("timestamp") == sample_date))

spot = aapl_day["underlying_price"][0]

print(f"=== AAPL Option Chain ({sample_date}) ===")
print(f"Underlying price: ${spot:.2f}")
print(f"Total options: {len(aapl_day):,}")
print(f"  Calls: {aapl_day.filter(pl.col('call_put') == 'C').height:,}")
print(f"  Puts: {aapl_day.filter(pl.col('call_put') == 'P').height:,}")
print(f"Expirations: {aapl_day['expiration'].n_unique()}")
print(f"Strikes: {aapl_day['strike'].n_unique()}")
print(f"Strike range: ${aapl_day['strike'].min():.2f} - ${aapl_day['strike'].max():.2f}")

# %%
# 按到期日汇总
exp_breakdown = (
    aapl_day.group_by("expiration")
    .agg([pl.len().alias("n_options"), pl.col("strike").n_unique().alias("n_strikes")])
    .sort("expiration")
)
print("\n=== AAPL Expirations ===")
exp_breakdown.head(10)

# %% [markdown]
# ### 3.2 期权链热力图
#
# 将完整期权链绘制为热力图：纵轴为行权价，横轴为到期日，颜色表示隐含波动率。
# 由此可以观察**波动率曲面**结构。

# %%
# 准备热力图数据：只保留 call、已收敛 IV 和合理 moneyness 区间
aapl_calls = (
    aapl_day.filter(
        (pl.col("call_put") == "C")
        & (pl.col("iv_convergence") == "Converged")
        & (pl.col("implied_vol") > 0)
        & (pl.col("implied_vol") < 2.0)  # 排除异常值
    )
    .with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
    .filter(pl.col("moneyness").is_between(0.7, 1.3))  # 聚焦可交易区间
)

# 构造热力图透视表
heatmap_data = (
    aapl_calls.select(["strike", "expiration", "implied_vol"])
    .sort(["expiration", "strike"])
    .to_pandas()
    .pivot(index="strike", columns="expiration", values="implied_vol")
)

# %%
fig = go.Figure(
    data=go.Heatmap(
        z=heatmap_data.values,
        x=[str(c) for c in heatmap_data.columns],
        y=heatmap_data.index,
        colorscale="Viridis",
        colorbar=dict(title="IV"),
    )
)

spot_float = float(spot)
fig.add_hline(y=spot_float, line_dash="dash", line_color="white")
fig.add_annotation(
    y=spot_float, x=0.95, xref="paper", text=f"Spot: ${spot_float:.0f}", showarrow=False
)

fig.update_layout(
    title=f"AAPL Option Chain - Implied Volatility Surface ({sample_date})",
    xaxis_title="Expiration",
    yaxis_title="Strike ($)",
    height=600,
)
fig.show()

# %% [markdown]
# **热力图读法**：
# - 固定行权价的水平切片表示期限结构，即 IV 如何随到期日变化；
# - 固定到期日的垂直切片表示 IV smile/skew，即 IV 如何随行权价变化；
# - ATM 附近通常颜色较深、IV 较低，两翼颜色较浅、IV 较高。

# %% [markdown]
# ## 4. 波动率曲面分析
#
# **隐含波动率曲面**是期权分析的核心表示，刻画 IV 在两个维度上的变化：
# 1. **Moneyness**，即行权价相对现货价的位置，对应 IV smile/skew；
# 2. **距离到期的时间**，对应 IV 期限结构。
#
# ### 4.1 IV Smile 与 Skew

# %%
# 最近到期日的 IV smile
nearest_exp = aapl_calls["expiration"].min()
aapl_smile = aapl_calls.filter(pl.col("expiration") == nearest_exp).sort("strike")

fig = px.scatter(
    aapl_smile.to_pandas(),
    x="moneyness",
    y="implied_vol",
    title=f"AAPL IV Smile - Nearest Expiration ({nearest_exp})",
    labels={"moneyness": "Moneyness (Strike/Spot)", "implied_vol": "Implied Volatility"},
    trendline="lowess",
)
fig.add_vline(x=1.0, line_dash="dash", line_color="gray")
fig.add_annotation(x=1.0, y=0.95, yref="paper", text="ATM", showarrow=False)
fig.show()

# %% [markdown]
# **IV Smile/Skew 解读**：
# - **Smile**：左侧 OTM put 和右侧 OTM call 的 IV 均高于 ATM；
# - **Skew**：曲线不对称，OTM put 的 IV 通常高于 OTM call；
# - **原因**：市场对下行保护，即崩盘保险的需求通常高于上行投机需求。

# %%
# 比较多个到期日的 smile
expirations = sorted(aapl_calls["expiration"].unique().to_list())[:4]  # 前四个到期日

smile_data = aapl_calls.filter(pl.col("expiration").is_in(expirations))

fig = px.scatter(
    smile_data.to_pandas(),
    x="moneyness",
    y="implied_vol",
    color="expiration",
    title="AAPL IV Smile Across Expirations",
    labels={"moneyness": "Moneyness", "implied_vol": "Implied Volatility"},
)
fig.add_vline(x=1.0, line_dash="dash", line_color="gray")
fig.show()

# %% [markdown]
# ### 4.2 IV 期限结构
#
# ATM IV 如何随到期日变化？

# %%
# ATM IV 期限结构，moneyness 取 0.98 至 1.02
atm_term = (
    aapl_calls.filter(pl.col("moneyness").is_between(0.98, 1.02))
    .group_by("expiration")
    .agg(
        [
            pl.col("implied_vol").mean().alias("iv_atm"),
            pl.col("days_to_maturity").first().alias("days"),
        ]
    )
    .sort("expiration")
)

fig = px.line(
    atm_term.to_pandas(),
    x="days",
    y="iv_atm",
    markers=True,
    title=f"AAPL ATM IV Term Structure ({sample_date})",
    labels={"days": "Days to Expiration", "iv_atm": "ATM Implied Volatility"},
)
fig.show()

# %% [markdown]
# **期限结构形态**：
# - **Contango（向上倾斜）**：短期平稳，远期不确定性更高；
# - **Backwardation（向下倾斜）**：市场预期短期存在压力或事件；
# - **Flat（平坦）**：不同期限的预期较为一致。

# %% [markdown]
# ### 4.3 三维波动率曲面
#
# 将 moneyness 与期限两个维度合并到一张曲面图中。

# %%
# 准备曲面数据
surface_data = (
    aapl_calls.filter(pl.col("days_to_maturity") <= 180)  # 聚焦 6 个月以内期限
    .select(["moneyness", "days_to_maturity", "implied_vol"])
    .to_pandas()
)

# 构造三维曲面
fig = go.Figure(
    data=[
        go.Mesh3d(
            x=surface_data["moneyness"],
            y=surface_data["days_to_maturity"],
            z=surface_data["implied_vol"],
            intensity=surface_data["implied_vol"],
            colorscale="Viridis",
            opacity=0.7,
        )
    ]
)

fig.update_layout(
    title=f"AAPL 3D Volatility Surface ({sample_date})",
    scene=dict(
        xaxis_title="Moneyness",
        yaxis_title="Days to Expiration",
        zaxis_title="Implied Volatility",
    ),
    height=600,
)
fig.show()

# %% [markdown]
# ## 5. 横截面分析
#
# 比较同一交易日八个标的的 ATM IV。相同方法可以扩展到完整 S&P 500 股票池；这里使用
# EDA 子集以控制计算规模。

# %%
# 计算样本日全部标的的 ATM IV
converged = options.filter(pl.col("iv_convergence") == "Converged")

cross_section = (
    converged.filter(pl.col("timestamp") == sample_date)
    .with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
    .filter(pl.col("moneyness").is_between(0.98, 1.02))
    .filter(pl.col("call_put") == "C")
    .group_by("symbol")
    .agg(
        [
            pl.col("implied_vol").mean().alias("iv_atm"),
            pl.col("underlying_price").first().alias("price"),
        ]
    )
    .sort("iv_atm", descending=True)
)

print(f"=== Cross-Sectional ATM IV ({sample_date}) ===")
print(f"Symbols: {len(cross_section)}")
print(f"IV range: {cross_section['iv_atm'].min():.1%} - {cross_section['iv_atm'].max():.1%}")
print(f"IV median: {cross_section['iv_atm'].median():.1%}")

# %%
# IV 最高的标的
print("\n=== Highest IV Names ===")
cross_section.head(10)

# %%
# IV 最低的标的
print("\n=== Lowest IV Names ===")
cross_section.tail(10)

# %%
# 股票池 IV 分布
fig = px.histogram(
    cross_section.to_pandas(),
    x="iv_atm",
    nbins=40,
    title=f"Cross-Sectional ATM IV Distribution ({sample_date})",
    labels={"iv_atm": "ATM Implied Volatility", "count": "Number of Symbols"},
)
median_iv = float(cross_section["iv_atm"].median())
fig.add_vline(x=median_iv, line_dash="dash", line_color="red")
fig.add_annotation(x=median_iv, y=0.95, yref="paper", text="Median", showarrow=False)
fig.show()

# %% [markdown]
# ## 6. 时间序列分析
#
# IV 如何随时间变化？2020 年 3 月的 COVID 冲击提供了一个典型样本。

# %%
# 日频 IV 汇总统计量
daily_iv = (
    converged.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
    .filter(pl.col("moneyness").is_between(0.98, 1.02))
    .filter(pl.col("call_put") == "C")
    .group_by("timestamp")
    .agg(
        [
            pl.col("implied_vol").mean().alias("iv_mean"),
            pl.col("implied_vol").median().alias("iv_median"),
            pl.col("implied_vol").quantile(0.1).alias("iv_p10"),
            pl.col("implied_vol").quantile(0.9).alias("iv_p90"),
            pl.col("symbol").n_unique().alias("n_symbols"),
        ]
    )
    .sort("timestamp")
)

# %%
# 在一个单元内完整构造 IV 演变图；若拆成两个单元，中间渲染结果会缺少标题和坐标轴标签。
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=daily_iv["timestamp"].to_list(),
        y=daily_iv["iv_p90"].to_list(),
        fill=None,
        mode="lines",
        line_color="lightblue",
        name="P90",
    )
)
fig.add_trace(
    go.Scatter(
        x=daily_iv["timestamp"].to_list(),
        y=daily_iv["iv_p10"].to_list(),
        fill="tonexty",
        mode="lines",
        line_color="lightblue",
        name="P10-P90 Range",
    )
)
fig.add_trace(
    go.Scatter(
        x=daily_iv["timestamp"].to_list(),
        y=daily_iv["iv_median"].to_list(),
        mode="lines",
        line_color="darkblue",
        line_width=2,
        name="Median IV",
    )
)

fig.add_vline(x="2020-03-16", line_dash="dash", line_color="red")
fig.add_vline(x="2020-03-23", line_dash="dash", line_color="green")
fig.add_annotation(x="2020-03-16", y=0.95, yref="paper", text="COVID Low", showarrow=False)
fig.add_annotation(x="2020-03-23", y=0.90, yref="paper", text="Market Bottom", showarrow=False)

fig.update_layout(
    title="S&P 500 Universe ATM IV Evolution (2020)",
    xaxis_title="Date",
    yaxis_title="Implied Volatility",
    height=500,
)
fig.show()

# %% [markdown]
# **主要观察**：
# - 2020 年 3 月中旬，ATM IV 的 90 分位数超过 100%；3 月 16 日 P90 峰值约为 115%，
#   横截面 ATM IV 中位数峰值接近 70%。
# - 一季度结束后，IV 仍显著高于冲击前水平；即使现货价格已经修复，IV 均值回归仍较慢。
# - 即便只看八个标的，也能观察到 IV 作为“恐慌指标”的典型形态：快速上升、缓慢回落。

# %% [markdown]
# ## 7. 执行成本代理变量：买卖价差
#
# 由于数据中没有成交量和持仓量，买卖价差是主要的流动性与执行成本指标。

# %%
# 计算价差指标
spread_analysis = (
    converged.with_columns(
        [
            (pl.col("ask") - pl.col("bid")).alias("spread_abs"),
            ((pl.col("ask") - pl.col("bid")) / pl.col("mid_price")).alias("spread_pct"),
            (pl.col("strike") / pl.col("underlying_price")).alias("moneyness"),
        ]
    )
    .filter(pl.col("mid_price") > 0.10)  # 排除低价期权
    .filter(pl.col("spread_pct") < 2.0)  # 排除异常值
)

print("=== Bid-Ask Spread Statistics ===")
spread_analysis.select(["spread_abs", "spread_pct"]).describe()

# %%
# 按 moneyness 汇总价差
spread_by_moneyness = (
    spread_analysis.filter(pl.col("moneyness").is_between(0.8, 1.2))
    .with_columns((pl.col("moneyness") * 20).round() / 20)  # 按 5% 间隔分箱
    .group_by("moneyness")
    .agg([pl.col("spread_pct").median().alias("median_spread")])
    .sort("moneyness")
)

fig = px.bar(
    spread_by_moneyness.to_pandas(),
    x="moneyness",
    y="median_spread",
    title="Median Bid-Ask Spread by Moneyness",
    labels={"moneyness": "Moneyness", "median_spread": "Median Spread (%)"},
)
fig.add_vline(x=1.0, line_dash="dash", line_color="gray")
fig.add_annotation(x=1.0, y=0.95, yref="paper", text="ATM", showarrow=False)
fig.show()

# %% [markdown]
# **价差特征**：
# - ATM 期权价差最窄，流动性最好；
# - OTM 期权流动性较差，价差更宽；
# - 深度 OTM 期权的价差可能超过 50%；
# - **实务含义**：可交易策略应优先关注 ATM 附近的行权价。

# %% [markdown]
# ## 8. 数据质量评估
#
# ### 8.1 IV 收敛率

# %%
# 收敛状态统计
convergence_stats = (
    options.group_by("iv_convergence")
    .len()
    .with_columns((pl.col("len") / pl.sum("len") * 100).alias("pct"))
    .sort("len", descending=True)
)

print("=== IV Convergence Status ===")
for row in convergence_stats.iter_rows(named=True):
    print(f"  {row['iv_convergence']}: {row['len']:,} ({row['pct']:.2f}%)")

# %%
# 使用水平柱状图而不是饼图：十种收敛类别会使饼图中的小扇区和标签互相重叠。
# 柱状图按占比排序，可以保持全部标签清晰可读。
convergence_pd = convergence_stats.to_pandas().sort_values("pct", ascending=True)
fig = go.Figure(
    data=go.Bar(
        x=convergence_pd["pct"],
        y=convergence_pd["iv_convergence"],
        orientation="h",
        text=[f"{v:.2f}%" for v in convergence_pd["pct"]],
        textposition="outside",
        marker_color="#4C72B0",
    )
)
fig.update_layout(
    title="IV Convergence Status Distribution",
    xaxis_title="Share of rows (%)",
    yaxis_title="Convergence status",
    template="plotly_white",
    height=460,
    margin=dict(l=170, r=100),
    xaxis=dict(range=[0, max(convergence_pd["pct"]) * 1.15]),
)
fig.show()

# %% [markdown]
# ### 8.2 数据覆盖分析

# %%
# 每日标的覆盖情况
daily_coverage = (
    converged.group_by("timestamp")
    .agg(
        [
            pl.col("symbol").n_unique().alias("n_symbols"),
            pl.len().alias("n_options"),
        ]
    )
    .sort("timestamp")
)

print("=== Daily Coverage (Converged Options) ===")
print(f"Mean symbols/day: {daily_coverage['n_symbols'].mean():.0f}")
print(f"Min symbols/day: {daily_coverage['n_symbols'].min()}")
print(f"Max symbols/day: {daily_coverage['n_symbols'].max()}")

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=("Symbols with Converged Options", "Total Converged Options"),
)

coverage_pd = daily_coverage.to_pandas()

fig.add_trace(
    go.Scatter(x=coverage_pd["timestamp"], y=coverage_pd["n_symbols"], name="Symbols"),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(x=coverage_pd["timestamp"], y=coverage_pd["n_options"], name="Options"),
    row=2,
    col=1,
)

fig.update_layout(height=500, title="Options Universe Coverage Over Time")
fig.show()

# %% [markdown]
# ### 8.3 Greeks 有效性检查

# %%
print("=== Greeks Validity Checks ===")

checks = converged.select(
    [
        # Delta 应位于 [-1, 1]
        ((pl.col("delta") >= -1.0) & (pl.col("delta") <= 1.0)).mean().alias("delta_in_bounds"),
        # Gamma 应为非负
        (pl.col("gamma") >= 0).mean().alias("gamma_non_negative"),
        # Vega 应为非负
        (pl.col("vega") >= 0).mean().alias("vega_non_negative"),
        # Theta 通常为负
        (pl.col("theta") <= 0.01).mean().alias("theta_typical"),
        # IV 应为正
        (pl.col("implied_vol") > 0).mean().alias("iv_positive"),
    ]
)

for col in checks.columns:
    pct = checks[col][0] * 100
    status = "PASS" if pct > 99.9 else ("WARN" if pct > 95 else "FAIL")
    print(f"  [{status}] {col}: {pct:.2f}%")

# %%
print("\n=== Greeks Summary Statistics ===")
converged.select(["delta", "gamma", "theta", "vega", "implied_vol"]).describe()

# %% [markdown]
# ### 8.4 Point-in-time 有效性检查

# %%
print("=== Point-in-Time Checks ===")

# 到期日不得早于观测日期
exp_check = options.filter(pl.col("expiration") < pl.col("timestamp"))
print(f"Expiration < Date violations: {len(exp_check):,}")

# 距到期天数不得为负
dtm_check = options.filter(pl.col("days_to_maturity") < 0)
print(f"Negative days_to_maturity: {len(dtm_check):,}")

if len(exp_check) == 0 and len(dtm_check) == 0:
    print("[OK] PASSED - No look-ahead bias detected")
else:
    print("[FAIL] FAILED - Data integrity issue")

# %% [markdown]
# ## 9. 信息含量初步检验
#
# IV 与收益率的关系有助于解释期权数据为何可能对标的收益率具有预测能力。

# %%
# 按标的和日期计算 ATM IV
atm_iv = (
    converged.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
    .filter(pl.col("moneyness").is_between(0.98, 1.02))
    .filter(pl.col("call_put") == "C")
    .with_columns((pl.col("moneyness") - 1.0).abs().alias("atm_distance"))
    .sort(["timestamp", "symbol", "atm_distance"])
    .group_by(["timestamp", "symbol"])
    .first()
    .select(["timestamp", "symbol", "implied_vol", "underlying_price"])
    .rename({"implied_vol": "iv_atm"})
)

# 与日频价格合并并计算收益率
panel = (
    atm_iv.join(
        daily.select(["timestamp", "symbol", "close"]), on=["timestamp", "symbol"], how="inner"
    )
    .sort(["symbol", "timestamp"])
    .with_columns(
        [
            pl.col("iv_atm").shift(5).over("symbol").alias("iv_atm_lag5"),
            pl.col("close").shift(-5).over("symbol").alias("close_fwd5"),
        ]
    )
    .with_columns(
        [
            (pl.col("iv_atm") - pl.col("iv_atm_lag5")).alias("iv_change_5d"),
            ((pl.col("close_fwd5") / pl.col("close")) - 1).alias("ret_fwd5"),
        ]
    )
    .drop_nulls(subset=["iv_change_5d", "ret_fwd5"])
)

# 相关系数
correlation = panel.select(pl.corr("iv_change_5d", "ret_fwd5").alias("corr"))[0, 0]
print("=== IV Change vs Forward Return ===")
print(f"Correlation: {correlation:.4f}")
print("Interpretation: Falling IV tends to precede positive returns")

# %%
# 五分位数组合分析
panel_ranked = (
    panel.with_columns(pl.col("iv_change_5d").rank().over("timestamp").alias("iv_rank_raw"))
    .with_columns(
        (pl.col("iv_rank_raw") / pl.col("iv_rank_raw").max().over("timestamp") * 100).alias(
            "iv_pct"
        )
    )
    .with_columns(
        pl.when(pl.col("iv_pct") <= 20)
        .then(1)
        .when(pl.col("iv_pct") <= 40)
        .then(2)
        .when(pl.col("iv_pct") <= 60)
        .then(3)
        .when(pl.col("iv_pct") <= 80)
        .then(4)
        .otherwise(5)
        .alias("iv_quintile")
    )
)

quintile_returns = (
    panel_ranked.group_by("iv_quintile")
    .agg(
        [
            pl.col("ret_fwd5").mean().alias("mean_ret"),
            pl.col("ret_fwd5").std().alias("std_ret"),
            pl.len().alias("n_obs"),
        ]
    )
    .sort("iv_quintile")
)

print("\n=== Forward Returns by IV Change Quintile ===")
print("(Q1 = largest IV decrease, Q5 = largest IV increase)")
quintile_returns

# %%
fig = px.bar(
    quintile_returns.to_pandas(),
    x="iv_quintile",
    y="mean_ret",
    title="5-Day Forward Returns by IV Change Quintile",
    labels={
        "iv_quintile": "IV Change Quintile (1=falling, 5=rising)",
        "mean_ret": "Mean 5-Day Return",
    },
)
fig.update_layout(xaxis=dict(tickmode="array", tickvals=[1, 2, 3, 4, 5]))
fig.show()

# %% [markdown]
# IV 变化与未来收益率的相关系数为 −0.08。在 2020 年八标的子集中，IV 降幅越大，随后五日
# 收益率越高；IV 升幅越大，随后收益率越低。上方五分位均值可用于观察该关系是否单调。
# 本 notebook 不检验统计显著性，也不检验样本外稳定性；第 9 章将通过 IC 分析严格评估
# 基于 IV 的特征。

# %% [markdown]
# ## 10. 数据质量汇总

# %%
total_rows = len(options)
converged_rows = len(converged)
converged_pct = converged_rows / total_rows * 100

print("=" * 70)
print("DATA QUALITY SUMMARY: S&P 500 OPTIONS")
print("=" * 70)

print("\n1. SCALE")
print(f"   Total options records: {total_rows:,}")
print(f"   Converged IV records: {converged_rows:,} ({converged_pct:.1f}%)")
print(f"   Unique underlyings: {options['symbol'].n_unique()}")
print(f"   Date range: {options['timestamp'].min()} to {options['timestamp'].max()}")

print("\n2. COVERAGE")
print(f"   Trading days: {daily_coverage['timestamp'].n_unique()}")
print(f"   Avg symbols/day: {daily_coverage['n_symbols'].mean():.0f}")
print(f"   Avg options/symbol/day: {options_per_symbol['n_options'].mean():.0f}")

print("\n3. DATA QUALITY")
print(f"   Point-in-time: {'PASS' if len(exp_check) == 0 else 'FAIL'}")
print("   Greeks validity: See checks above")
print(f"   Convergence rate: {converged_pct:.1f}%")

print("\n4. EXECUTION PROXY")
print(
    f"   Median ATM spread: {spread_by_moneyness.filter(pl.col('moneyness') == 1.0)['median_spread'][0]:.1%}"
)

print("\n5. INFORMATION CONTENT")
print(f"   IV-Return Correlation: {correlation:.4f}")

print("\n" + "=" * 70)
print("DATASET SUPPORTS TWO CASE STUDIES:")
print("  sp500_equity_option_analytics — IV features used to trade equities")
print("  sp500_options                  — short-straddle harvest with daily delta hedge")
print("=" * 70)

# %% [markdown]
# ## 要点
#
# 1. **规模（EDA 子集）**：2020 年八个代表性 S&P 500 标的约有 520 万条期权记录。完整
#    AlgoSeek 面板覆盖更广的指数成分；本 notebook 为加快探索而有意抽取子集。
# 2. **结构**：每个标的每日包含数十个到期日和 100 多个行权价，期权链形成
#    `行权价 × 到期日 × call/put` 三维网格。
# 3. **质量**：69.6% 的记录满足 `iv_convergence == "Converged"`。其他状态表示 IV 由
#    外推得到或求解失败，正式分析时应排除。
# 4. **Greeks**：预计算 Black-Scholes 敏感度边界合理。在超过 99.9% 的已收敛记录中，
#    Δ 位于 [-1, 1]，Γ ≥ 0，ν ≥ 0，θ ≤ 0。
# 5. **波动率曲面**：该子集中可以清楚观察 smile、skew 和期限结构；三维曲面把两个轴
#    合并到一张图中。
# 6. **信息含量**：样本内五日 IV 变化与未来五日股票收益率的相关系数为 −0.08，
#    即 IV 下降通常对应正收益。这为第 8 章构造 IV 特征提供了动机。
# 7. **执行约束**：ATM 买卖价差中位数约为 6%；深度 OTM 价差迅速扩大，因此可交易策略
#    通常应限制在平值附近的行权价。
#
# ## 数据局限
#
# - **没有成交量和持仓量**：无法直接按流动性筛选。
# - **只有日频快照**：无法研究 gamma scalping 所需的日内动态。
# - **只能使用价差代理**：买卖价差是唯一可用的执行成本指标。
#
# ## 后续内容
#
# - `08_options_greeks_computation`：从头计算 Greeks，并与本例使用的供应商数值对照。
# - 第 8 章：构造用于 ML 的 IV 曲面特征。
# - 第 9 章：基于模型的特征提取，包括 PCA 与 autoencoder。
# - 第 12 章：股票和期权目标的 ML 模型。
# - 第 16 章：使用这些特征进行回测。
