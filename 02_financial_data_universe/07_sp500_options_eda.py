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
# <a id="sp-500-options-analytics"></a>
#
# # S&P 500 期权数据分析
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 研究目的
#
# 对 AlgoSeek S&P 500 期权数据集的 2020 年八标的 EDA 子集进行分析，包括期权链结构、
# 隐含波动率曲面、数据质量，以及为后续期权案例研究提供动机的初步预测信息检验。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 读取期权链，定位行权价、到期日及 call/put 配对。
# - 构造并可视化隐含波动率微笑、期限结构和波动率曲面。
# - 使用 IV 收敛状态与 Greeks 有效性条件清洗期权数据。
# - 在横截面上量化 IV 变化与未来收益率的基准关系。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# §2.2，“The asset-class market data landscape”中的衍生品部分。
#
# <a id="prerequisites"></a>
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

from datetime import date

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_sp500_daily_bars, load_sp500_options_eda
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 已声明参数
#
# 分析范围内的所有参数都在此处声明，而不在下文重复写成字面量；读者可以在一个单元中看到 Notebook 的完整范围，
# Papermill 也可以在 CI 中覆盖其中任意参数。
#
# 两个行权价内外区间参数有明确依据。`ATM_BAND` 刻意设置得较窄：平值隐含波动率应在单个行权价上读取，扩大区间
# 会混入波动率微笑的影响。`CHAIN_BAND` 足够宽，可以显示微笑形状，同时不让远端翼部——这些位置的报价可能过时，
# 买卖价差也很大——主导颜色刻度。

# %% tags=["parameters"]
START_DATE = "2020-01-01"
END_DATE = "2020-12-31"
DAILY_START_DATE = "2020-01-01"

# 行权价内外区间（行权价 / 现货价格）。
ATM_BAND = (0.98, 1.02)
CHAIN_BAND = (0.7, 1.3)

# 信息含量部分使用的未来收益期限，单位为交易日。
FORWARD_DAYS = 5

# 到期天数超过该值的期权会单独绘制，而不与行权价数量更多的近期期权链放在一起。
SURFACE_MAX_DAYS = 180

# 价差部分有意使用比 CHAIN_BAND 更宽的区间，因为该部分关注的正是翼部情况。
SPREAD_BAND = (0.5, 1.5)

# 价差汇总中的“近平值”区间；超出该区间的两侧均视为“远离平值”。
WING_BAND = (0.9, 1.1)

# 价格低于此值的期权以 tick 而非价差报价，因此根据这些期权计算百分比价差，反映的更多是最小报价单位，而非流动性。
MIN_MID_PRICE = 0.10

# 2020 年市场回撤期间 S&P 500 的收盘低点。这是一个有明确日期的外部事实，并非本 Notebook 的计算结果，因此在此
# 直接声明而不是计算；同一张图中与之并列的 IV 峰值*则是计算结果*，绘制两者的目的正是说明它们并非发生在同一天。
SPX_TROUGH_DATE = "2020-03-23"

# %% [markdown]
# <a id="1-options-primer-for-ml-practitioners"></a>
#
# ## 1. 面向 ML 研究者的期权基础
#
# 在检查数据前，先明确期权数据与现货数据的主要区别，以及两者如何互补。
#
# <a id="what-is-an-option"></a>
#
# ### 什么是期权？
#
# 期权是一种**衍生品合约**，赋予持有人在指定日期（到期日）前以指定价格（行权价）
# 买入或卖出标的资产的权利，但不承担必须执行的义务。
#
# | 类型 | 权利 | 获利条件 |
# |------|-------|-----------------|
# | **Call** | 按行权价买入 | 标的价格高于行权价 |
# | **Put** | 按行权价卖出 | 标的价格低于行权价 |
#
# <a id="why-options-data-matters-for-ml"></a>
#
# ### 期权数据为何对机器学习重要
#
# 期权价格包含现货价格没有直接给出的**前瞻信息**：
#
# 1. **隐含波动率（IV）**：市场对未来波动率的预期；
# 2. **IV 偏斜（Skew）**：下行保护与上行敞口的相对需求；
# 3. **期限结构**：预期如何随时间尺度变化；
# 4. **Greeks**：量化风险敞口的敏感度指标。
#
# 这些信息可用于预测：
# - 未来已实现波动率；
# - 通过订单流或持仓反映的标的价格变动；
# - 通过 skew 反映的尾部风险事件。
#
# <a id="moneyness-in-at-and-out-of-the-money"></a>
#
# ### 价内、平值与价外
#
# 价内外状态描述期权行权价与当前现货价格之间的关系：
#
# | Moneyness | Call（行权价与现货价） | Put（行权价与现货价） | 特征 |
# |-----------|----------------------|---------------------|-----------------|
# | **ITM**（价内） | 行权价 < 现货价 | 行权价 > 现货价 | 具有内在价值 |
# | **ATM**（平值） | 行权价 ≈ 现货价 | 行权价 ≈ 现货价 | 时间价值通常最高 |
# | **OTM**（价外） | 行权价 > 现货价 | 行权价 < 现货价 | 只有时间价值 |
#
# 本 Notebook 使用**行权价除以现货价格**定义价内外状态。比值为 1 表示平值；小于 1 时，看涨期权为价内、
# 看跌期权为价外；大于 1 时则相反。
#
# <a id="option-value-components"></a>
#
# ### 期权价值的组成部分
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
# <a id="2-dataset-overview"></a>
#
# ## 2. 数据集概览
#
# <a id="data-schema"></a>
#
# ### 数据结构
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
# <a id="iv-convergence-codes"></a>
#
# ### IV 收敛状态代码
#
# `iv_convergence` 记录供应商的求解器如何得到每个隐含波动率，也是决定哪些行可用的字段。该代码由两部分组成：
# 求解器接收的数据类型（普通报价对应 `Converged`，接近零的买价对应 `SmallBid`，价格等于内在价值对应
# `IntrVal`，完全无法求解时对应 `Failed`）；若直接求解失败，则记录替代数值的生成方式（`FlatExtrapol`、
# `LinInterp` 或根据看跌看涨平价得到的 `PutCallPair`）。
#
# 下方会从数据中读取实际出现的完整代码集合，而不在此处手工列举。供应商一旦增加代码，手写的求解器代码表就会
# 过时；如果读者相信旧表，就可能按与文件不匹配的集合筛选数据。
#
# 本 Notebook 只使用 `Converged` 进行分析。其他状态对应外推、插值，或根据配对的另一侧推导；这些值都不是直接
# 根据对应报价求解出的隐含波动率。

# %%
options = load_sp500_options_eda(
    start_date=START_DATE,
    end_date=END_DATE,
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
    end_date=END_DATE,
)

print("\n=== S&P 500 Daily Prices ===")
print(f"Total rows: {len(daily):,}")
print(f"Symbols: {daily['symbol'].n_unique()}")
print(f"Date range: {daily['timestamp'].min()} to {daily['timestamp'].max()}")

# %% [markdown]
# <a id="what-the-solver-actually-returned"></a>
#
# ### 求解器实际返回的内容

# %%
convergence_inventory = (
    options.group_by("iv_convergence")
    .len()
    .with_columns((100 * pl.col("len") / pl.sum("len")).alias("pct"))
    .sort("len", descending=True)
)
print(f"Distinct iv_convergence codes in this file: {convergence_inventory.height}")
print(
    f"Rows solved directly from the quote: "
    f"{convergence_inventory.filter(pl.col('iv_convergence') == 'Converged')['pct'][0]:.2f}%"
)
convergence_inventory

# %% [markdown]
# <a id="schema-preview"></a>
#
# ### 数据结构预览

# %%
options.head(3)

# %% [markdown]
# <a id="3-option-chain-structure"></a>
#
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
    title="Options per symbol per day",
    labels={"n_options": "Number of Options per Symbol/Day", "count": "Frequency"},
)
median_options = float(options_per_symbol["n_options"].median())
fig.add_vline(x=median_options, line_dash="dash", line_color=COLORS["negative"])
fig.add_annotation(x=median_options, y=0.95, yref="paper", text="Median", showarrow=False)
fig.update_layout(showlegend=False)
show_plotly_with_alt(
    fig,
    "A histogram of how many option contracts each underlying carries on each trading day, with a dashed vertical line marking the median. The bulk of the mass sits in a broad hump with a long tail to the right.",
)

# %% [markdown]
# <a id="one-chain-in-full-aapl"></a>
#
# ### 完整期权链示例：AAPL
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
# <a id="the-chain-as-a-heatmap"></a>
#
# ### 用热力图展示期权链
#
# 纵轴表示行权价，横轴表示到期日，颜色表示隐含波动率：一张图展示整个曲面。
#
# 图表只绘制期权链中的近期部分。完整期权链包含两年以上的到期日，而这些远期到期日每个只有少数行权价。若使用
# 分类轴绘制，它们会占据大部分图宽；而几乎包含所有行权价的近期期权则会被挤压到左侧的一条细缝中，使图表在最
# 缺少信息的区域显得大部分为空白。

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
    .filter(pl.col("moneyness").is_between(*CHAIN_BAND))
)

heatmap_source = aapl_calls.filter(pl.col("days_to_maturity") <= SURFACE_MAX_DAYS)
heatmap_data = (
    heatmap_source.select(["strike", "expiration", "implied_vol"])
    .sort(["expiration", "strike"])
    .to_pandas()
    .pivot(index="strike", columns="expiration", values="implied_vol")
)
print(
    f"Heatmap covers {heatmap_data.shape[1]} expirations within {SURFACE_MAX_DAYS} days and "
    f"{heatmap_data.shape[0]} strikes"
)

# %%
fig = go.Figure(
    data=go.Heatmap(
        z=heatmap_data.values,
        x=[str(c) for c in heatmap_data.columns],
        y=heatmap_data.index,
        colorscale=[[0, COLORS["silver"]], [1, COLORS["blue"]]],
        colorbar=dict(title="IV"),
    )
)

spot_float = float(spot)
fig.add_hline(y=spot_float, line_dash="dash", line_color=COLORS["negative"])
fig.add_annotation(
    y=spot_float,
    x=0.02,
    xref="paper",
    yshift=12,
    text="Spot",
    showarrow=False,
    font=dict(color=COLORS["negative"]),
)

fig.update_layout(
    title="AAPL option chain: implied volatility by strike and expiration",
    xaxis_title="Expiration",
    yaxis_title="Strike ($)",
    height=600,
)
show_plotly_with_alt(
    fig,
    "A heatmap with expiration dates along the horizontal axis and strike prices up the vertical axis, shaded from pale for low implied volatility to dark for high, with a dashed horizontal line marking the spot price. The darkest cells sit in the bottom-left corner, at the lowest strikes and nearest expirations. Moving up the strike axis the shading fades to almost nothing in a band around the spot line, then darkens again to a uniform mid grey across the highest strikes. Moving right along the expiration axis the shading flattens out. Many cells are blank, because a strike is listed for some expirations and not others.",
)

# %% [markdown]
# **解读热力图。** 固定一个行权价沿水平方向查看，得到的是期限结构：该行权价的波动率价格如何随到期日延后而
# 变化。固定一个到期日沿垂直方向查看，得到的是微笑曲线：隐含波动率如何随行权价偏离现货价而变化。颜色越深，
# 隐含波动率越高。
#
# 最深的格子位于左下角，即最低行权价和最近到期日的位置。这是期权链中用于防范崩盘的区域，也是波动率成本最高
# 的区域。
#
# 从下往上读取一列，微笑曲线会以颜色深浅而非线条呈现：低行权价处颜色较深，现货价附近的一段区域几乎为白色，
# 高行权价处颜色再次加深。两端颜色深浅不同，体现了偏斜；但需注意，下文的微笑分析会进一步说明，这里显示的是
# 看涨期权，因此低行权价端对应价内看涨期权，而不是常见解释中所指的价外看跌期权。从左向右读取一行，随着到期日
# 延后，波动率变化趋于平缓，这表示期限结构逐渐收敛到长期水平。
#
# 空白格子并非数据缺陷造成的缺失。有些行权价只在部分到期日挂牌，因此网格本来就是稀疏的；任何拟合该曲面的
# 模型都必须在这些空隙间进行插值，而不能假定它们已经填满。

# %% [markdown]
# <a id="4-volatility-surface-analysis"></a>
#
# ## 4. 波动率曲面分析
#
# **隐含波动率曲面**是期权分析的核心表示，刻画 IV 在两个维度上的变化：
# 1. **Moneyness**，即行权价相对现货价的位置，对应 IV smile/skew；
# 2. **距离到期的时间**，对应 IV 期限结构。
#
# <a id="the-smile-and-the-skew"></a>
#
# ### 微笑曲线与偏斜

# %%
# 最近到期日的 IV smile
nearest_exp = aapl_calls["expiration"].min()
aapl_smile = aapl_calls.filter(pl.col("expiration") == nearest_exp).sort("strike")

fig = px.scatter(
    aapl_smile.to_pandas(),
    x="moneyness",
    y="implied_vol",
    title="AAPL implied volatility by moneyness, nearest expiration",
    labels={"moneyness": "Moneyness (Strike/Spot)", "implied_vol": "Implied Volatility"},
    trendline="lowess",
)
fig.add_vline(x=1.0, line_dash="dash", line_color=COLORS["neutral"])
fig.add_annotation(x=1.0, y=0.95, yref="paper", text="ATM", showarrow=False)
show_plotly_with_alt(
    fig,
    "A scatter of implied volatility against moneyness for the nearest expiration, with a smoothed trend line through it and a dashed vertical line at moneyness one. The points trace a clear U: falling from the left edge to a flat minimum just above moneyness one, then rising steadily across the whole right half to finish well above where they started.",
)

# %% [markdown]
# 这条曲线呈微笑形状：平值附近的隐含波动率最低，向两侧逐渐上升。无论行权价高于还是低于现货价格，远离现货价
# 的期权隐含波动率都高于接近现货价的期权。
#
# 曲线也并不对称，这种不对称就是偏斜。需要谨慎的是通常附加于偏斜的解释：人们通常认为，市场为下行保护支付的
# 价格高于上行敞口；该解释比较的是价外**看跌期权**与价外看涨期权。但这条曲线上的每个点都是看涨期权，因此
# 左半部分对应的是价内看涨期权，而非价外看跌期权。
#
# 这两种期权是不同合约，因此不能不加论证地将一种视为另一种。看跌看涨平价关系提供了论证依据：相同行权价和到期日
# 的看涨期权与看跌期权联系紧密，理论上应隐含几乎相同的波动率。该数据文件可以回答它们是否确实如此，所以下一个
# 单元会检验这一点。

# %%
_exp = nearest_exp
_pair = (
    aapl_day.filter(
        (pl.col("expiration") == _exp)
        & (pl.col("iv_convergence") == "Converged")
        & (pl.col("implied_vol") > 0)
    )
    .select("strike", "call_put", "implied_vol")
    .pivot(on="call_put", index="strike", values="implied_vol")
    .drop_nulls()
    .with_columns((pl.col("C") - pl.col("P")).abs().alias("iv_gap"))
    .sort("strike")
)
print(f"Strikes with a converged IV on both sides at the nearest expiration: {_pair.height}")
if _pair.height:
    print(f"  median absolute call-put IV difference: {_pair['iv_gap'].median():.4f}")
    print(f"  90th percentile: {_pair['iv_gap'].quantile(0.9):.4f}")
    print(f"  largest: {_pair['iv_gap'].max():.4f}")

# %%
# 比较多个到期日的 smile
expirations = sorted(aapl_calls["expiration"].unique().to_list())[:4]  # 前四个到期日

smile_data = aapl_calls.filter(pl.col("expiration").is_in(expirations))

fig = px.scatter(
    smile_data.to_pandas(),
    x="moneyness",
    y="implied_vol",
    color="expiration",
    title="AAPL implied volatility by moneyness, four expirations",
    labels={"moneyness": "Moneyness", "implied_vol": "Implied Volatility"},
)
fig.add_vline(x=1.0, line_dash="dash", line_color=COLORS["neutral"])
show_plotly_with_alt(
    fig,
    "A scatter of implied volatility against moneyness, coloured by expiration date, with a dashed vertical line at moneyness one. Each expiration forms its own curve; the curves are stacked rather than overlapping.",
)

# %% [markdown]
# <a id="the-term-structure"></a>
#
# ### 期限结构
#
# 平值 IV 如何随到期日变化？

# %%
# ATM IV 期限结构，moneyness 取 0.98 至 1.02
atm_term = (
    aapl_calls.filter(pl.col("moneyness").is_between(*ATM_BAND))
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
    title="AAPL at-the-money implied volatility by days to expiration",
    labels={"days": "Days to Expiration", "iv_atm": "ATM Implied Volatility"},
)
show_plotly_with_alt(
    fig,
    "A line with markers showing at-the-money implied volatility against days to expiration, running out beyond two years. The line begins low at the shortest expiry, jumps sharply to its highest point within the first month or so, falls back over the next hundred days, and then runs almost flat and slightly below that peak across the entire remaining range.",
)

# %% [markdown]
# **期限结构形态**：
# - **Contango（向上倾斜）**：短期平稳，远期不确定性更高；
# - **Backwardation（向下倾斜）**：市场预期短期存在压力或事件；
# - **Flat（平坦）**：不同期限的预期较为一致。

# %% [markdown]
# <a id="both-dimensions-at-once"></a>
#
# ### 同时观察两个维度
#
# 将价内外状态与期限两个维度合并到一张曲面图中。

# %%
# 准备曲面数据
surface_data = (
    aapl_calls.filter(pl.col("days_to_maturity") <= SURFACE_MAX_DAYS)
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
            colorscale=[[0, COLORS["silver"]], [1, COLORS["blue"]]],
            opacity=0.7,
        )
    ]
)

fig.update_layout(
    title="AAPL implied volatility by moneyness and days to expiration",
    scene=dict(
        xaxis_title="Moneyness",
        yaxis_title="Days to Expiration",
        zaxis_title="Implied Volatility",
    ),
    height=600,
)
show_plotly_with_alt(
    fig,
    "A three-dimensional mesh surface with moneyness on one horizontal axis, days to expiration on the other, and implied volatility as height, shaded by the same height. The surface slopes across both axes rather than being flat.",
)

# %% [markdown]
# <a id="5-cross-sectional-analysis"></a>
#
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
    .filter(pl.col("moneyness").is_between(*ATM_BAND))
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
    title="At-the-money implied volatility across the eight underlyings",
    labels={"iv_atm": "ATM Implied Volatility", "count": "Number of Symbols"},
)
median_iv = float(cross_section["iv_atm"].median())
fig.add_vline(x=median_iv, line_dash="dash", line_color=COLORS["negative"])
fig.add_annotation(x=median_iv, y=0.95, yref="paper", text="Median", showarrow=False)
show_plotly_with_alt(
    fig,
    "A histogram of at-the-money implied volatility across the eight underlyings on a single day, with a dashed vertical line at the median. With only eight values the bars are sparse.",
)

# %% [markdown]
# <a id="6-time-series-analysis"></a>
#
# ## 6. 时间序列分析
#
# IV 如何随时间变化？2020 年 3 月的 COVID 冲击提供了一个典型样本。

# %%
# 日频 IV 汇总统计量
daily_iv = (
    converged.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
    .filter(pl.col("moneyness").is_between(*ATM_BAND))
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

# %% [markdown]
# 阴影带和曲线在同一个单元中构造。若将 Plotly 图形拆分到两个单元中，半成品也会被渲染出来；这样一来，没有
# 标题和坐标轴标签的图表就会出现在 Notebook 中，位于完整图表的上方。

# %%
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=daily_iv["timestamp"].to_list(),
        y=daily_iv["iv_p90"].to_list(),
        fill=None,
        mode="lines",
        line_color=COLORS["slate"],
        name="P90",
    )
)
fig.add_trace(
    go.Scatter(
        x=daily_iv["timestamp"].to_list(),
        y=daily_iv["iv_p10"].to_list(),
        fill="tonexty",
        mode="lines",
        line_color=COLORS["slate"],
        name="P10-P90 Range",
    )
)
fig.add_trace(
    go.Scatter(
        x=daily_iv["timestamp"].to_list(),
        y=daily_iv["iv_median"].to_list(),
        mode="lines",
        line_color=COLORS["blue"],
        line_width=2,
        name="Median IV",
    )
)

_iv_peak_date = daily_iv.sort("iv_p90", descending=True)[0, "timestamp"]
fig.add_vline(x=_iv_peak_date, line_dash="dash", line_color=COLORS["negative"])
fig.add_vline(x=SPX_TROUGH_DATE, line_dash="dash", line_color=COLORS["positive"])
fig.add_annotation(x=_iv_peak_date, y=0.95, yref="paper", text="IV peak", showarrow=False)
fig.add_annotation(x=SPX_TROUGH_DATE, y=0.90, yref="paper", text="S&P 500 trough", showarrow=False)

fig.update_layout(
    title="At-the-money implied volatility over 2020",
    xaxis_title="Date",
    yaxis_title="Implied Volatility",
    height=500,
)
show_plotly_with_alt(
    fig,
    "A time series across 2020 of the median at-the-money implied volatility across the eight underlyings, drawn as a line inside a shaded band running from the tenth to the ninetieth percentile. The band is narrow and low through January and February, jumps to several times its previous width and height in March, and narrows and falls gradually through the rest of the year without returning to where it started. Two dashed vertical lines mark dates in March.",
)

# %% [markdown]
# %%
_peak = daily_iv.sort("iv_p90", descending=True)[0]
_jan = daily_iv.filter(pl.col("timestamp").dt.month() == 1)
_dec = daily_iv.filter(pl.col("timestamp").dt.month() == 12)
print(f"Highest 90th-percentile ATM IV: {_peak['iv_p90'][0]:.1%} on {_peak['timestamp'][0]}")
print(f"  cross-sectional median that day: {_peak['iv_median'][0]:.1%}")
print(
    f"  days on which the 90th percentile exceeded 100%: {daily_iv.filter(pl.col('iv_p90') > 1.0).height}"
)
print(f"January median ATM IV: {_jan['iv_median'].mean():.1%}")
print(f"December median ATM IV: {_dec['iv_median'].mean():.1%}")

# %% [markdown]
# 波动率尖峰来得迅速，回落却并不迅速。3 月的数周内，隐含波动率数倍上升；到年底时仍高于年初水平，而此时指数
# 本身早已恢复数月。这种不对称性使隐含波动率值得作为特征使用：它并非对价格变动的重复表达，因为其回归速度与
# 价格不同。
#
# 虚线以另一种方式说明了同一观点。市场为未来波动率支付最高价格的日期，并非市场触底的日期——预期波动率峰值
# 领先于价格低点。若将两条线都标为“新冠疫情低点”之类的名称，就会遮蔽这张图要展示的关键差距。

# %% [markdown]
# <a id="7-execution-cost-proxy-bid-ask-spreads"></a>
#
# ## 7. 执行成本代理变量：买卖价差
#
# 由于数据中没有成交量和持仓量，买卖价差是主要的流动性与执行成本指标。

# %%
# 计算价差指标
spread_analysis = converged.with_columns(
    [
        (pl.col("ask") - pl.col("bid")).alias("spread_abs"),
        ((pl.col("ask") - pl.col("bid")) / pl.col("mid_price")).alias("spread_pct"),
        (pl.col("strike") / pl.col("underlying_price")).alias("moneyness"),
    ]
).filter(pl.col("mid_price") > MIN_MID_PRICE)

print("=== Bid-Ask Spread Statistics ===")
spread_analysis.select(["spread_abs", "spread_pct"]).describe()

# %% [markdown]
# 按价内外状态以 5% 为间隔分组，并报告每组的中位数和第 90 百分位。只看中位数会低估问题：行权价难以交易，
# 并非因为其典型价差，而是因为它有多频繁地以远高于典型水平的价差报价；随着行权价远离平值，这两个统计量会
# 显著分离。

# %%
spread_by_moneyness = (
    spread_analysis.filter(pl.col("moneyness").is_between(*SPREAD_BAND))
    .with_columns((pl.col("moneyness") * 20).round() / 20)
    .group_by("moneyness")
    .agg(
        pl.col("spread_pct").median().alias("median_spread"),
        pl.col("spread_pct").quantile(0.9).alias("p90_spread"),
        (pl.col("spread_pct") > 0.5).mean().alias("share_over_50pct"),
        pl.len().alias("n"),
    )
    .sort("moneyness")
)

_spread_pd = spread_by_moneyness.to_pandas()
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=_spread_pd["moneyness"],
        y=_spread_pd["median_spread"],
        name="Median",
        marker_color=COLORS["blue"],
    )
)
fig.add_trace(
    go.Scatter(
        x=_spread_pd["moneyness"],
        y=_spread_pd["p90_spread"],
        name="90th percentile",
        mode="lines+markers",
        line=dict(color=COLORS["amber"], width=2),
    )
)
fig.update_layout(
    title="Bid-ask spread by moneyness",
    xaxis_title="Moneyness (strike / spot)",
    yaxis_title="Spread as a share of mid price",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)
fig.add_vline(x=1.0, line_dash="dash", line_color=COLORS["neutral"])
fig.add_annotation(x=1.0, y=0.95, yref="paper", text="ATM", showarrow=False)
show_plotly_with_alt(
    fig,
    "Bars of the median bid-ask spread as a percentage of the mid price, against moneyness buckets, with a dashed vertical line at moneyness one.",
)

# %% [markdown]
# 下方两项汇总直接根据报价计算，而非根据图表分组计算。各组报价数量差异很大，因此对各组第 90 百分位取中位数，
# 并不等于任何总体的第 90 百分位；而对各组超限比例取平均，则会让报价稀少的远翼分组与报价密集的平值附近分组
# 获得相同权重。
#
# 任一分组都可能为空，具体取决于期权链的宽度：如果某一翼部边界的一侧有行权价，另一侧没有行权价，该侧分组就
# 会为空。空数据框的分位数为 null，而按百分比格式化 null 会报错，因此该单元会说明分组为空，而不会为没有数据
# 的集合打印数值。

# %%
_in_band = spread_analysis.filter(pl.col("moneyness").is_between(*SPREAD_BAND))
_near = _in_band.filter(pl.col("moneyness").is_between(*WING_BAND))
_wings = _in_band.filter(~pl.col("moneyness").is_between(*WING_BAND))

for label, frame in [("Near the money", _near), ("Away from it", _wings)]:
    if not frame.height:
        print(f"{label:16s} n={0:9,}  no contracts in this band, nothing to summarise")
        continue
    print(
        f"{label:16s} n={frame.height:9,}  median {frame['spread_pct'].median():6.1%}  "
        f"90th pct {frame['spread_pct'].quantile(0.9):6.1%}  "
        f"wider than half the mid {(frame['spread_pct'] > 0.5).mean():5.1%}"
    )

# %% [markdown]
# 两组之间的价差中位数几乎没有变化；若只看中位数，可能会认为价内外状态几乎不会给策略带来成本。第 90 百分位
# 则显示出不同情况，而且这是具有约束意义的指标：远离平值时的价差远超平值附近的两倍，超过中间价一半的报价也
# 常见数倍。
#
# 实际应用中需要考虑使用哪项统计量。若根据该资产池的价差中位数校准成本模型，那么平值附近的估计大致合理，
# 但对翼部会过于乐观；而买入凸性策略恰恰会在翼部交易。
#
# 数据能够回答的问题也仅限于此。该文件没有成交量和持仓量，因此价差只是流动性的代理变量，而非直接度量；无人
# 交易的合约价差很宽，与全天都有交易的合约价差很宽，含义并不相同。

# %% [markdown]
# <a id="8-data-quality-assessment"></a>
#
# ## 8. 数据质量评估
#
# <a id="iv-convergence-rates"></a>
#
# ### IV 收敛率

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

# %% [markdown]
# 使用水平条形图而非饼图。代码数量较多，各类别占比又极不均衡；如果绘制成饼图，小类别就会变成非常细的扇区，
# 标签彼此重叠而无法阅读。这里的小类别尤其值得关注，因为读者需要决定是否保留这些行。

# %%
convergence_pd = convergence_stats.to_pandas().sort_values("pct", ascending=True)
fig = go.Figure(
    data=go.Bar(
        x=convergence_pd["pct"],
        y=convergence_pd["iv_convergence"],
        orientation="h",
        text=[f"{v:.2f}%" for v in convergence_pd["pct"]],
        textposition="outside",
        marker_color=COLORS["blue"],
    )
)
fig.update_layout(
    title="Share of rows by IV convergence code",
    xaxis_title="Share of rows (%)",
    yaxis_title="Convergence status",
    height=460,
    margin=dict(l=170, r=100),
    xaxis=dict(range=[0, max(convergence_pd["pct"]) * 1.15]),
)
show_plotly_with_alt(
    fig,
    "A horizontal bar chart of what share of rows each IV convergence code accounts for, sorted with the largest at the top and the percentage written at the end of each bar. One bar is far longer than the rest.",
)

# %% [markdown]
# <a id="coverage-over-time"></a>
#
# ### 覆盖范围随时间的变化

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

fig.update_layout(height=500, title="Converged options available per day")
show_plotly_with_alt(
    fig,
    "Two stacked time-series panels sharing a date axis across 2020. The upper panel counts the underlyings with converged options each day and the lower counts the converged contracts.",
)

# %% [markdown]
# <a id="greeks-validation"></a>
#
# ### Greeks 验证
#
# 这五项边界中的四项是 Black-Scholes 公式推导出的数学事实，而不是数据集可能满足也可能不满足的性质：delta
# 位于 [-1, 1]，多头期权的 gamma 和 vega 非负，隐含波动率为正。任何一项被违反，都说明供应商数据有缺陷。
#
# 第五项则不是。几乎所有期权的 theta 都非正，但并非全部如此：深度价内的欧式看跌期权可以从将收到的行权价中
# 获得利息，这可能超过时间衰减。因此，theta 的满足比例预计不会达到 100%；关键在于其偏离幅度是否与上述解释
# 相符。
#
# 因此，每一行都会报告精确占比和越界行数，而不是根据某个阈值给出通过或失败的判断。这里的阈值很可能会被选成
# 让 theta“通过”的数值，反而掩盖了唯一值得关注的结果。

# %%
checks = converged.select(
    [
        ((pl.col("delta") >= -1.0) & (pl.col("delta") <= 1.0)).mean().alias("delta_within_pm1"),
        (pl.col("gamma") >= 0).mean().alias("gamma_non_negative"),
        (pl.col("vega") >= 0).mean().alias("vega_non_negative"),
        (pl.col("theta") <= 0).mean().alias("theta_non_positive"),
        (pl.col("implied_vol") > 0).mean().alias("iv_positive"),
    ]
)

print(f"Greeks bounds over {len(converged):,} converged rows:")
for col in checks.columns:
    share = checks[col][0]
    breaches = round((1 - share) * len(converged))
    verdict = "holds" if breaches == 0 else f"{breaches:,} rows outside"
    print(f"  {col:22s} {100 * share:8.4f}%   {verdict}")

# %%
print("\n=== Greeks Summary Statistics ===")
converged.select(["delta", "gamma", "theta", "vega", "implied_vol"]).describe()

# %% [markdown]
# <a id="point-in-time-validation"></a>
#
# ### 时点正确性验证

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
# <a id="9-information-content-preview"></a>
#
# ## 9. 信息含量初步检验
#
# IV 与收益率的关系有助于解释期权数据为何可能对标的收益率具有预测能力。

# %%
# 按标的和日期计算 ATM IV
atm_iv = (
    converged.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
    .filter(pl.col("moneyness").is_between(*ATM_BAND))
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
            pl.col("iv_atm").shift(FORWARD_DAYS).over("symbol").alias("iv_atm_lag5"),
            pl.col("close").shift(-FORWARD_DAYS).over("symbol").alias("close_fwd5"),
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

correlation = panel.select(pl.corr("iv_change_5d", "ret_fwd5").alias("corr"))[0, 0]
print(f"Rows: {len(panel):,} over {panel['symbol'].n_unique()} symbols")
print(
    f"Correlation of {FORWARD_DAYS}-day IV change with {FORWARD_DAYS}-day forward return: "
    f"{correlation:+.3f}"
)

# %% [markdown]
# <a id="what-that-correlation-is-and-what-it-is-not"></a>
#
# ### 该相关系数说明了什么、没有说明什么
#
# 该数值较小且为负。在解读它之前，应先明确哪些因素会使它不可靠。
#
# **观测值并不独立。** 相关系数两端都根据日频数据的滚动窗口计算，因此相邻行有五天中的四天重叠。有效样本量
# 约为行数的五分之一；若显著性检验将这些行视为相互独立，置信程度会被夸大两倍以上。
#
# **这里有八个标的，并非真正的横截面。** 下方所有结果都基于单一年份内的少数大盘股聚合而来，因此总体结果可能
# 主要由其中一两个标的决定。
#
# **样本年份是 2020 年。** 一个单独的事件就剧烈推动了隐含波动率和价格同步变化；全样本相关性可能只反映了这场
# 事件，而不包含其他信息。
#
# 第一项是必须说明、且无法在此消除的限制。第二和第三项则可以检验，因此下文会进行检查。

# %%
_by_symbol = (
    panel.group_by("symbol")
    .agg(pl.corr("iv_change_5d", "ret_fwd5").alias("corr"), pl.len().alias("n"))
    .sort("corr")
)

_crash = panel.filter(
    pl.col("timestamp").dt.date().is_between(date(2020, 2, 15), date(2020, 4, 30))
)
_calm = panel.filter(
    ~pl.col("timestamp").dt.date().is_between(date(2020, 2, 15), date(2020, 4, 30))
)
_spaced = (
    panel.sort(["symbol", "timestamp"])
    .with_columns(pl.int_range(pl.len()).over("symbol").alias("_i"))
    .filter(pl.col("_i") % FORWARD_DAYS == 0)
)

print(f"Whole sample:                     n={len(panel):5,}  corr {correlation:+.3f}")
print(
    f"Excluding 15 Feb to 30 Apr 2020:  n={len(_calm):5,}  corr "
    f"{_calm.select(pl.corr('iv_change_5d', 'ret_fwd5'))[0, 0]:+.3f}"
)
print(
    f"Inside that window only:          n={len(_crash):5,}  corr "
    f"{_crash.select(pl.corr('iv_change_5d', 'ret_fwd5'))[0, 0]:+.3f}"
)
print(
    f"Non-overlapping windows only:     n={len(_spaced):5,}  corr "
    f"{_spaced.select(pl.corr('iv_change_5d', 'ret_fwd5'))[0, 0]:+.3f}"
)
print(
    f"\nPer symbol ({_by_symbol.filter(pl.col('corr') < 0).height} of "
    f"{_by_symbol.height} negative):"
)
_by_symbol

# %% [markdown]
# 这一关系并非由市场崩盘造成。移除崩盘前后十周的数据后，相关系数仍与原值接近，而没有坍塌；如果它坍塌了，
# 就会推翻原有结果，但实际并未发生。改用不重叠窗口也没有削弱该关系。
#
# 按标的拆分的表格则提供了较弱的证据。八个标的大多具有相同方向，但并非全部如此，而且标的之间的差异大于总体
# 数值。在只有八个标的的情况下，这既不意外，也不能令人放心：序列数量太少，无法区分共同效应与某一年少数大型
# 科技和金融股之间的偶然关系。
#
# 因此，严谨的解读应是：这是一个值得继续检验的假设，而非研究结论。第 9 章会在真实横截面和更长历史中将其作为
# 信息系数进行评估，届时才能确认或否定这一假设。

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

print("Forward returns by IV-change quintile (Q1 = largest decrease, Q5 = largest increase)")
print(
    f"Each quintile is formed within a day across {panel['symbol'].n_unique()} symbols, so a "
    f"'quintile' here holds one or two names"
)
quintile_returns

# %%
fig = px.bar(
    quintile_returns.to_pandas(),
    x="iv_quintile",
    y="mean_ret",
    title="Mean forward return by IV-change quintile",
    labels={
        "iv_quintile": "IV Change Quintile (1=falling, 5=rising)",
        "mean_ret": "Mean 5-Day Return",
    },
)
fig.update_layout(xaxis=dict(tickmode="array", tickvals=[1, 2, 3, 4, 5]))
show_plotly_with_alt(
    fig,
    "Bars of the mean forward return for each of five quintiles of five-day implied-volatility change, ordered from the largest decreases on the left to the largest increases on the right. The first bar is much the tallest, the second is about a third of it, the third is near zero, the fourth dips slightly below zero and the fifth returns to just above it.",
)

# %% [markdown]
# 这些柱形并非单调变化。隐含波动率降幅最大的两个五分位组平均收益明显为正，其余组接近零；最后一组还再次转为
# 上升，而非继续下降。因此，图中支持的是隐含波动率大幅下降先于正收益这一关系，而非效应随区间逐级变化；对于
# 这种形状，假设线性关系的相关系数并不是合适的总结指标。
#
# 五分位柱形图重述了相关性结果，也继承了它的所有局限，此外还有一项自身局限：将八个标的分成五组后，每天每组
# 只有一到两个标的，因此每根柱子是少数观测值的平均，而非组合平均。值得关注的是形状，而不是柱高的具体数值。
#
# 本节确立的是一个方向，以及继续研究的理由。隐含波动率下降与未来正收益相对应，这与恐慌消退时收获波动率风险
# 溢价的解释相符，但也可能有其他几种解释，而当前数据无法将它们区分开。第 9 章会对该特征进行适当检验。

# %% [markdown]
# <a id="10-data-quality-summary"></a>
#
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
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **收敛状态代码决定哪些行可以使用。** 该文件约有三分之一的隐含波动率是通过外推、插值或利用看跌看涨配对的
#    另一侧推导得到，而非根据对应报价求解。上方会打印精确占比和完整代码集合，而不在此处列出，因为供应商一旦
#    增加新代码，人工维护的代码清单就会出错——该文件中的代码数量是读者可能想到的五种代码的两倍。
#
# 2. **结构。** 每个标的每天都有数十个到期日和多个行权价，因此期权链是由行权价、到期日和看涨/看跌类型构成的
#    三维网格；本 Notebook 的每个部分都是对该网格进行的一种切片。
#
# 3. **五项 Greeks 边界中有四项是数学约束，另一项则不是。** 在每条已收敛记录中，delta 都位于正负 1 之间，
#    gamma 和 vega 非负，隐含波动率为正。theta 则不满足这一条件，而且它也不应始终满足：深度价内的欧式看跌期权
#    可以从将收到的行权价中获得利息，收益可能超过时间衰减。偏离比例较小，且与该解释预测的幅度一致。若人为
#    设定阈值让 theta “通过”，就会掩盖唯一值得阅读的结果。
#
# 4. **该切片呈现了波动率曲面。** 在一年内的八个标的上，都能看到微笑、偏斜和期限结构。这使该切片适合用于
#    教学展示曲面形状，但样本规模远不足以支持关于曲面形状的结论。
#
# 5. **隐含波动率迅速飙升、缓慢回落。** 2020 年 3 月的数周内，隐含波动率上升数倍；到 12 月时，即使指数早已
#    恢复，波动率仍未回到 1 月的水平。预期波动率达到峰值的日期并非指数触底的日期，图中标出了两者以显示其间
#    的差距。
#
# 6. **价差通过尾部而非中位数对翼部造成成本压力。** 平值附近与远离平值处的价差中位数几乎相同，第 90 百分位
#    却不是如此；在翼部，超过中间价一半的报价常见数倍。根据中位数拟合的成本模型在平值附近大致正确，却会在买入
#    凸性策略希望交易的翼部严重低估成本。
#
# 7. **IV 与收益的关系是一项假设，而非研究发现。** 相关性较小且为负；移除崩盘窗口或改用不重叠窗口后，数值
#    变化不大。但由于滚动窗口的构造方式，观测行彼此重叠；标的只有八个，并非真实横截面；而且并非所有标的都呈现
#    相同方向。第 9 章会在适合检验的条件下进行评估。
#
# <a id="data-limitations"></a>
#
# ## 数据局限
#
# - **没有成交量/持仓量**：无法直接按流动性筛选。
# - **只有日频快照**：无法观察用于 Gamma scalping 的日内动态。
# - **以价差作为代理指标**：买卖价差是唯一可用的执行成本指标。
#
# <a id="next-steps"></a>
#
# ## 后续步骤
#
# - `08_options_greeks_computation`：从头计算 Greeks，并与此处使用的供应商数值进行验证。
# - 第 8 章：为机器学习构建 IV 曲面特征。
# - 第 9 章：基于模型提取特征（PCA、自编码器）。
# - 第 12 章：针对股票和期权目标构建机器学习模型。
# - 第 16 章：使用这些特征进行回测。
