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
# <a id="market-impact-scenarios-and-capacity-analysis"></a>
#
# # 市场冲击场景与容量分析
#
# **Docker 镜像**：`ml4t`
#
# **市场冲击**是订单自身造成的交易成本：买入会消耗订单簿中挂出的卖单，因此最后一股的成交价格会比第一股更差。与佣金和点差不同，市场冲击会随订单规模增长，因此它决定了策略在交易成本吞噬收益优势之前能够管理多少资金，即策略的**容量**。
#
# 标准模型认为，市场冲击随**参与率**的平方根增长；参与率是订单占日成交量的比例。本 notebook 明确写出该模型，说明实际校准其系数需要哪些信息，利用分钟级市场数据检验能推进到哪一步，展示一天中可用于交易的成交量何时出现，并对数据足以支持容量分析的市场计算模型容量。
#
# **学习目标：**
# - 写出平方根价格冲击模型，列出各输入项，并说明哪些可从市场数据中读取、哪些需要自己的执行记录
# - 衡量股票价格在一分钟内如何随交易方向变化，并说明为何这一测量不能证明交易导致了价格变动
# - 将横截面估计斜率与其不确定性一并解读，而非只看点估计
# - 解读日内成交量分布，并说明它对固定规模订单意味着什么
# - 计算在价格冲击耗尽给定毛收益之前，策略能够管理多少资金，并列出该数值依赖的全部假设
#
# **书中对应内容：**第18章第18.3节、第18.4节和第18.8节
#
# **前置条件：**能够访问六个市场面板、VIX，以及包含按价格变动方向分类成交量字段的授权 NASDAQ-100 分钟线。

# %%
"""按计量单位进行市场冲击场景分析和容量分析。"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from _cost_analysis import (
    compute_adv,
    estimate_kyle_lambda,
)
from IPython.display import Markdown, display

from data import (
    load_cme_futures,
    load_crypto_perps,
    load_etfs,
    load_fx_pairs,
    load_macro,
    load_nasdaq100_bars,
    load_sp500_daily_bars,
)
from utils.paths import REPO_ROOT
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 50
SEED = 42
NQ100_SYMBOLS = 100
NQ100_START_DATE = "2021-10-01"
NQ100_END_DATE = "2021-12-31"
VOL_WINDOW = 20
ADV_WINDOW = 20
GROSS_ALPHA_BPS = 50
TURNOVER_PER_REBALANCE = 0.30
MAX_FEASIBLE_PARTICIPATION = 0.20
MODEL_REFERENCE_PARTICIPATION = 0.01
PLOT_CLIP_QUANTILE = 0.005

# %%
set_global_seeds(SEED)


# %% [markdown]
# 各项设置的作用：
#
# - `MAX_SYMBOLS` 限制每个描述性面板纳入的品种数量，`NQ100_SYMBOLS` 限制分钟线样本量。`NQ100_START_DATE` 和 `NQ100_END_DATE` 将样本限定为一个季度，可避免加载授权分钟数据时等待过久。
# - `VOL_WINDOW` 和 `ADV_WINDOW` 均为20个交易时段，因此波动率和日均成交量都在约一个交易月的窗口内测量。它们决定价格冲击模型的输入对市场状况变化响应有多快。
# - `GROSS_ALPHA_BPS` 表示策略每次再平衡时扣除成本前取得的收益；`TURNOVER_PER_REBALANCE` 表示为获得该收益而交易的资本比例。两者共同决定策略能够承受多少市场冲击：若毛收益为50个基点，而订单冲击成本也是50个基点，净收益便为零。
# - `MAX_FEASIBLE_PARTICIPATION` 是容量曲线展示范围内最大的日成交量占比。它是模型适用范围的明确上限，并非对交易何时变得不可能的估计；平方根定律的拟合订单规模远小于这一上限。
# - `MODEL_REFERENCE_PARTICIPATION` 是线性模型和平方根模型对齐时的参与率，以便在比较两种模型时只考察其曲线形状。
# - `PLOT_CLIP_QUANTILE` 在单品种散点图的两个坐标轴两端隐藏最极端的观测值，以便看清大部分散点；所有拟合均使用全部观测值。

# %% [markdown]
# <a id="1-descriptive-market-panels"></a>
#
# ## 1. 市场描述性面板
#
# 市场冲击以价格比例表示，因此跨市场比较时需先将各市场成交量换算为统一单位，但这并不总是可行。成交股数乘以成交价格即为成交金额；合约数乘以价格还需要合约乘数。外汇数据流记录的成交量是价格更新次数，完全无法换算。下方各面板按原始单位构建，本节末尾的表格会说明哪些市场可以计算美元计价的容量。
#
# 每个面板都根据整个样本期成交量筛选最活跃的品种，因此在决定窗口起点纳入哪些品种时使用了窗口末尾的信息。这对描述一组高流动性品种可以接受，但不适用于回测。


# %%
def keep_top_symbols(df: pl.DataFrame, entity_col: str) -> pl.DataFrame:
    """将描述性面板筛选为成交最活跃的品种。"""
    if MAX_SYMBOLS <= 0:
        return df
    top = df.group_by(entity_col).agg(pl.col("volume").mean()).sort("volume", descending=True)
    top_entities = top.head(MAX_SYMBOLS)[entity_col].to_list()
    return df.filter(pl.col(entity_col).is_in(top_entities))


# %% [markdown]
# <a id="rolling-descriptive-features"></a>
#
# ### 滚动描述性特征
#
# 价格冲击模型需要每天每个品种的两个数值：波动率和成交量。二者都按过去20个交易时段的滚动窗口计算，且窗口截至当前日，而非前一日。因此它们描述的是样本。策略若要在某日上午决定如何交易，就必须使用截至前一收盘日的窗口，因为当日成交量和价格区间只有在交易结束后才可知。


# %%
def add_impact_features(
    df: pl.DataFrame,
    entity_col: str,
    time_col: str = "timestamp",
) -> pl.DataFrame:
    """在各品种内添加收益、原始单位的 ADV 和波动率。"""
    return df.sort([entity_col, time_col]).with_columns(
        ret=pl.col("close").pct_change().over(entity_col),
        adv_native=compute_adv(pl.col("volume"), ADV_WINDOW).over(entity_col),
        sigma=pl.col("close")
        .pct_change()
        .over(entity_col)
        .rolling_std(VOL_WINDOW)
        .over(entity_col),
    )


# %% [markdown]
# <a id="etf-and-crypto-panels"></a>
#
# ### ETF 与加密货币面板
#
# ETF 复权价格与观测成交股数无法还原历史美元成交额。只有逐根价格柱计算价格乘以基础资产成交量，再汇总后，加密货币计价成交额才有效。

# %%
daily_stats = {}
entity_cols = {}
time_cols = {}
volume_units = {}

etfs = keep_top_symbols(load_etfs(), "symbol")
daily_stats["ETFs"] = add_impact_features(etfs, "symbol")
entity_cols["ETFs"], time_cols["ETFs"] = "symbol", "timestamp"
volume_units["ETFs"] = "shares with adjusted price; no historical USD notional"

crypto = keep_top_symbols(load_crypto_perps(frequency="8h"), "symbol")
crypto_daily = (
    crypto.sort(["symbol", "timestamp"])
    .with_columns(
        activity_date=pl.col("timestamp").dt.date(),
        bar_turnover_usd=pl.col("close") * pl.col("volume"),
    )
    .group_by(["symbol", "activity_date"])
    .agg(
        close=pl.col("close").last(),
        volume=pl.col("volume").sum(),
        daily_turnover_usd=pl.col("bar_turnover_usd").sum(),
    )
    .rename({"activity_date": "timestamp"})
)
daily_stats["Crypto Perps"] = add_impact_features(crypto_daily, "symbol")
entity_cols["Crypto Perps"], time_cols["Crypto Perps"] = "symbol", "timestamp"
volume_units["Crypto Perps"] = "base asset; bar-level conversion to USDT turnover"

# %% [markdown]
# <a id="cme-futures-panel"></a>
#
# ### CME 期货面板
#
# 期货成交量按合约数计。美元成交额需要合约乘数，可由最小变动价位价值除以最小变动价位大小得到。收益使用连续合约调整后的价格；名义金额则使用实际成交价格。

# %%
spec_path = REPO_ROOT / "data" / "futures" / "market" / "futures_specs.yaml"
product_specs = yaml.safe_load(spec_path.read_text())["products"]
multiplier_df = pl.DataFrame(
    [
        {
            "product": product,
            "price_multiplier": float(spec["tick_value"]) / float(spec["tick_size"]),
        }
        for product, spec in product_specs.items()
    ]
)

futures = load_cme_futures(tenors=[0]).rename({"session_date": "timestamp"})
futures = keep_top_symbols(futures, "product").join(
    multiplier_df,
    on="product",
    how="left",
)
missing_multipliers = futures.filter(pl.col("price_multiplier").is_null())["product"].unique()
if len(missing_multipliers) > 0:
    raise ValueError(f"Missing CME multipliers for: {sorted(missing_multipliers.to_list())}")

# %%
cme_daily = futures.select(
    "product",
    "timestamp",
    pl.col("adj_close").alias("close"),
    "raw_close",
    "volume",
    "price_multiplier",
).with_columns(
    daily_turnover_usd=pl.col("volume") * pl.col("raw_close") * pl.col("price_multiplier")
)
daily_stats["CME Futures"] = add_impact_features(cme_daily, "product")
entity_cols["CME Futures"], time_cols["CME Futures"] = "product", "timestamp"
volume_units["CME Futures"] = "contracts; multiplier-adjusted USD notional"

# %% [markdown]
# <a id="fx-and-sp-500-panels"></a>
#
# ### 外汇与 S&P 500 面板
#
# OANDA 成交量表示报价更新活动，因此外汇不参与美元容量比较。S&P 500 价格柱提供成交价格和成交股数，可逐行计算美元成交额。

# %%
fx = keep_top_symbols(load_fx_pairs(frequency="daily"), "symbol")
daily_stats["FX Pairs"] = add_impact_features(fx, "symbol")
entity_cols["FX Pairs"], time_cols["FX Pairs"] = "symbol", "timestamp"
volume_units["FX Pairs"] = "OANDA ticks; no traded notional"

sp500 = keep_top_symbols(load_sp500_daily_bars(), "symbol").with_columns(
    daily_turnover_usd=pl.col("close") * pl.col("volume")
)
daily_stats["S&P 500 Equities"] = add_impact_features(sp500, "symbol")
entity_cols["S&P 500 Equities"], time_cols["S&P 500 Equities"] = "symbol", "timestamp"
volume_units["S&P 500 Equities"] = "shares; traded-price USD notional"

# %% [markdown]
# <a id="nasdaq-100-daily-panel"></a>
#
# ### NASDAQ-100 日频面板
#
# 数据加载器的默认路径会保留常规交易时段的价格柱。在调用 `last()` 前排序，可明确选出日收盘价，而非依赖输入顺序。

# %%
nq_daily = (
    load_nasdaq100_bars(
        start_date=NQ100_START_DATE,
        end_date=NQ100_END_DATE,
        lazy=True,
    )
    .select("timestamp", "symbol", "close", "volume")
    .sort(["symbol", "timestamp"])
    .with_columns(activity_date=pl.col("timestamp").dt.date())
    .group_by(["symbol", "activity_date"])
    .agg(close=pl.col("close").last(), volume=pl.col("volume").sum())
    .rename({"activity_date": "timestamp"})
    .collect()
    .sort(["symbol", "timestamp"])
)
nq_daily = keep_top_symbols(nq_daily, "symbol").with_columns(
    daily_turnover_usd=pl.col("close") * pl.col("volume")
)
daily_stats["NASDAQ-100"] = add_impact_features(nq_daily, "symbol")
entity_cols["NASDAQ-100"], time_cols["NASDAQ-100"] = "symbol", "timestamp"
volume_units["NASDAQ-100"] = "shares; traded-price USD notional"

# %% [markdown]
# <a id="panel-contract"></a>
#
# ### 面板口径
#
# 不同的历史区间和原始计量单位使得跨市场排名不可行。绘制任何场景前，应先通过此表明确样本范围。

# %%
panel_summary = pl.DataFrame(
    [
        {
            "market": name,
            "rows": len(df),
            "entities": df[entity_cols[name]].n_unique(),
            "start": df[time_cols[name]].min(),
            "end": df[time_cols[name]].max(),
            "volume_contract": volume_units[name],
            "supports_usd_capacity": "daily_turnover_usd" in df.columns,
        }
        for name, df in daily_stats.items()
    ]
)
panel_summary

# %% [markdown]
# **解读**：`supports_usd_capacity` 列决定哪些市场会出现在后续容量分析中。加密货币、应用合约乘数后的 CME 期货，以及两个美国股票面板都能换算为美元金额；ETF 和外汇面板则不行，原因见其 `volume_contract` 条目。

# %% [markdown]
# <a id="2-square-root-impact-scenarios"></a>
#
# ## 2. 平方根价格冲击场景
#
# 多数机构成本估算从以下模型开始：
#
# $$\text{Impact} = \sigma \cdot \eta \cdot \sqrt{\frac{Q}{V}}$$
#
# 其中，$\sigma$ 是品种的日波动率，$Q$ 是订单规模，$V$ 是日均成交量，$\eta$ 则是必须通过其他途径获得的系数。
#
# 前三项都可从市场数据中测得，$\eta$ 则不能。它表示给定参与率会消耗多少波动率；要观测这一数值，唯一方法是比较自己订单实际支付的成本与决定发送订单时的价格。Almgren, R., Thum, C., Hauptmann, E., and Li, H., "Direct Estimation of Equity Market Impact", *Risk* 18(7), 58-62, 介绍了这一流程及其所需数据。
#
# 此处没有执行记录，因此下方系数是明确设定的假设值，而非估计结果。它们是按各市场通常预期的价格冲击程度排列的近似数值；本节关注的是模型如何使用这些系数，而不是系数本身。

# %%
ETA_SCENARIO = {
    "ETFs": 0.10,
    "S&P 500 Equities": 0.15,
    "NASDAQ-100": 0.12,
    "CME Futures": 0.08,
    "Crypto Perps": 0.30,
    "FX Pairs": 0.05,
}

scenario_rows = []
for name, df in daily_stats.items():
    valid = df.filter(pl.col("sigma").is_not_null() & (pl.col("sigma") > 0))
    med_sigma = valid["sigma"].median()
    if med_sigma is None:
        continue
    eta = ETA_SCENARIO[name]
    scenario_rows.append(
        {
            "market": name,
            "eta_assumption": eta,
            "median_daily_sigma": med_sigma,
            "impact_ref_bps": (med_sigma * eta * np.sqrt(MODEL_REFERENCE_PARTICIPATION) * 10_000),
            "observations": len(valid),
        }
    )

scenario_df = pl.DataFrame(scenario_rows).sort("impact_ref_bps")
scenario_df

# %% [markdown]
# **解读**：这些行之间的差异由两个因素决定，但只有其中一个经过测量。`median_daily_sigma` 来自各面板自身的价格历史，`eta_assumption` 则是上方手动设定的假设值。某个市场在图表中显得成本高，是在所选假设下得出的；表格将两列分开，使这一点保持清晰。

# %% [markdown]
# <a id="scenario-curves"></a>
#
# ### 场景曲线
#
# 在一系列参与率范围内绘制同一模型。关键在于平方根对曲线形状的影响：订单规模较小时曲线最陡，因此参与率最初的一段所需成本比例高于最后一段；订单规模翻倍时，每美元成交额的成本约上升40%，而非翻倍。

# %%
participation_rates = np.linspace(0.001, 0.10, 100)
market_colors = {
    "ETFs": COLORS["blue"],
    "Crypto Perps": COLORS["amber"],
    "CME Futures": COLORS["copper"],
    "FX Pairs": COLORS["recede"],
    "S&P 500 Equities": COLORS["positive"],
    "NASDAQ-100": COLORS["negative"],
}

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
for row in scenario_df.iter_rows(named=True):
    name = row["market"]
    eta = row["eta_assumption"]
    med_sigma = row["median_daily_sigma"]
    impact_bps = med_sigma * eta * np.sqrt(participation_rates) * 10_000
    ax.plot(
        participation_rates * 100,
        impact_bps,
        color=market_colors[name],
        label=f"{name} (eta={eta:.2f})",
    )

ax.set_xlabel("Participation Rate (%)")
ax.set_ylabel("Modeled Impact (bps)")
add_message_title(
    ax,
    "Modeled impact against participation rate, one curve per market",
    subtitle="Square-root model with retrospective median daily volatility",
)
ax.legend(loc="upper left", fontsize=9)
ax.set_xlim(0, 10)

show_with_alt(
    fig,
    "Six concave impact curves against participation rate, one per market, fanning out from a "
    "common origin. The crypto curve climbs steeply and dominates the vertical range; the three "
    "cheapest markets stay flat against the bottom of the plot across the whole range, more than "
    "an order of magnitude below it, with FX lowest.",
)

# %% tags=["results"]
lowest_scenario = scenario_df.row(0, named=True)
highest_scenario = scenario_df.row(-1, named=True)
display(
    Markdown(
        f"**Scenario reading:** At {MODEL_REFERENCE_PARTICIPATION:.0%} participation, modeled "
        f"impact spans {lowest_scenario['impact_ref_bps']:.2f} bps for "
        f"{lowest_scenario['market']} to {highest_scenario['impact_ref_bps']:.2f} bps for "
        f"{highest_scenario['market']}, a factor of "
        f"{highest_scenario['impact_ref_bps'] / lowest_scenario['impact_ref_bps']:.0f}. Both the "
        "volatility and the stated coefficient contribute to that spread."
    )
)

# %% [markdown]
# <a id="3-how-far-market-data-gets-you-toward-a-coefficient"></a>
#
# ## 3. 市场数据能帮助我们估计系数到什么程度
#
# 第2节指出，估计 $\eta$ 需要自己的执行记录。本节探讨没有这些记录时还能测量什么，并利用公开市场数据中最接近这一目标的信息：单一方向的交易是否伴随着价格同向变动。
#
# 逐笔记录并不注明是哪一方发起交易，因此必须推断。**tick rule（逐笔变动规则）**将高于上一笔成交价的交易判定为买方发起，将低于上一笔的交易判定为卖方发起；其依据是，急于买入者会主动买入卖价，急于卖出者会主动卖出至买价。分钟线已按此规则分类上涨成交量和下跌成交量，两者之差就是该分钟的**带符号订单流**：上涨成交量大于下跌成交量时为正。
#
# 用该带符号订单流回归分钟收益，可得到模型所用单位的斜率：
#
# $$r_t^{bps} = \lambda_{part}\left(10^4\frac{Q_t}{ADV}\right) + \varepsilon_t.$$
#
# 先用日均成交量对订单流归一化，再将等式两侧都换算为基点，便可比较不同股票的斜率：同样的百分比变动，对一百美元的股票和十美元的股票对应的美分数不同；一千股在两者中的意义也不同。
#
# 该斜率并不是价格冲击估计值。订单流和收益是在同一分钟内测量的，因此数据无法说明订单流先于价格变动。利好消息到来的一分钟里，可能同时出现买入和价格上涨，而两者都是由消息造成的。本章第18.4节区分了数据本身无法识别的两种影响：订单停止后会消退的**暂时冲击**，以及交易所揭示信息带来的**永久冲击**。


# %% [markdown]
# <a id="restore-the-regular-session"></a>
#
# ### 恢复常规交易时段
#
# 微观结构数据流会有意绕过数据加载器的时段筛选，因此在品种排序或拟合斜率前，必须在此恢复 09:30–16:00 ET 交易时段。这些时段以外成交稀少、点差较宽；若保留这些数据，每个回归都会包含当天噪声最大的分钟。


# %%
def regular_session_mask(timestamp_col: str = "timestamp") -> pl.Expr:
    """返回文档规定的美国股票常规交易时段掩码。"""
    hour = pl.col(timestamp_col).dt.hour()
    minute = pl.col(timestamp_col).dt.minute()
    return ((hour > 9) | ((hour == 9) & (minute >= 30))) & (hour < 16)


# %% [markdown]
# <a id="load-and-reconcile-the-signed-flow-sample"></a>
#
# ### 加载并核对带符号订单流样本


# %%
def session_integrity_ledger(
    raw: pl.DataFrame,
    regular: pl.DataFrame,
    selected: pl.DataFrame,
) -> pl.DataFrame:
    """核对原始分钟行、时段筛选后的分钟行和最终选中的分钟行。"""
    unique_keys = selected.select(pl.struct("symbol", "timestamp").n_unique()).item()
    return pl.DataFrame(
        {
            "population": [
                "Raw rows",
                "Outside regular session",
                "Regular rows",
                "Selected rows",
                "Duplicate keys",
            ],
            "rows": [
                len(raw),
                len(raw) - len(regular),
                len(regular),
                len(selected),
                len(selected) - unique_keys,
            ],
        }
    )


# %%
def load_nq_signed_flow_sample() -> tuple[pl.DataFrame, pl.DataFrame]:
    """加载常规交易时段的高流动性样本及其行数核对台账。"""
    raw = load_nasdaq100_bars(
        start_date=NQ100_START_DATE,
        end_date=NQ100_END_DATE,
        include_microstructure=True,
    ).select(
        "timestamp",
        "symbol",
        "volume",
        "last_trade_price",
        "uptick_volume",
        "downtick_volume",
    )
    regular = raw.filter(regular_session_mask())
    n_symbols = NQ100_SYMBOLS if NQ100_SYMBOLS > 0 else regular["symbol"].n_unique()
    top_symbols = (
        regular.group_by("symbol")
        .agg(pl.col("volume").sum())
        .sort("volume", descending=True)
        .head(n_symbols)["symbol"]
        .to_list()
    )
    selected = regular.filter(pl.col("symbol").is_in(top_symbols))
    return selected, session_integrity_ledger(raw, regular, selected)


# %%
nq_micro, nq_integrity = load_nq_signed_flow_sample()
if nq_micro.is_empty():
    raise ValueError("No regular-session NASDAQ-100 microstructure rows in the selected window.")
nq_integrity

# %% [markdown]
# 品种按整个季度的成交量排序，因此这描述的是2021年末的一个高流动性样本，而非任何人都能事先选出的投资范围。

# %% [markdown]
# <a id="build-tick-rule-signed-flow"></a>
#
# ### 根据 tick rule 构建带符号订单流
#
# 收益必须与配对的订单流在同一分钟内测量，因此前一价格必须取自**同一交易时段**的前一分钟。若跨时段边界沿用前值，就会将首分钟订单流与隔夜变动配对；隔夜变动的量级可能相差一个数量级，因为市场关闭的15小时内消息不断累积，却无人能够交易。因此，每日首分钟没有前一价格，会从样本中剔除。

# %%
nq_flow = (
    nq_micro.sort(["symbol", "timestamp"])
    .filter(
        pl.col("last_trade_price").is_not_null()
        & (pl.col("last_trade_price") > 0)
        & pl.col("uptick_volume").is_not_null()
        & pl.col("downtick_volume").is_not_null()
    )
    .with_columns(session_date=pl.col("timestamp").dt.date())
    .with_columns(prior_price=pl.col("last_trade_price").shift(1).over(["symbol", "session_date"]))
    .with_columns(
        signed_volume=(pl.col("uptick_volume") - pl.col("downtick_volume")).cast(pl.Float64),
        price_return_bps=(pl.col("last_trade_price") / pl.col("prior_price") - 1) * 10_000,
    )
    .filter(
        pl.col("price_return_bps").is_not_null()
        & pl.col("price_return_bps").is_finite()
        & pl.col("signed_volume").is_not_null()
        & (pl.col("signed_volume") != 0)
    )
)

flow_summary = pl.DataFrame(
    {
        "regular_rows": [len(nq_micro)],
        "signed_flow_rows": [len(nq_flow)],
        "sessions": [nq_flow["session_date"].n_unique()],
        "symbols": [nq_flow["symbol"].n_unique()],
    }
)
flow_summary

# %% [markdown]
# <a id="estimate-a-price-normalized-coefficient"></a>
#
# ### 估计价格归一化系数
#
# 每个品种分别进行一次回归，并用各自的日均成交股数归一化带符号订单流，使斜率等式两侧都处于模型所用单位。
#
# 此处使用**Huber 回归**而非普通最小二乘。最小二乘会对每个残差平方，因此少数因无关原因出现价格跳变的分钟，就可能决定整个季度的斜率。Huber 对较小残差平方、对较大残差取绝对值，从而限制任何单个分钟对拟合线的影响。代价是拟合线不再最小化平方误差，因此旁边按平方误差定义的 R-squared 可能为负。这并不表示拟合失败，而是说明稳健拟合有意不追逐平方误差准则所偏好的离群值。


# %%
def estimate_normalized_lambda(symbol: str, flow: pl.DataFrame) -> dict | None:
    """估计单个品种每个带符号参与率基点对应的收益基点数。"""
    sym_data = flow.filter(pl.col("symbol") == symbol)
    if len(sym_data) < 100:
        return None
    daily = (
        sym_data.with_columns(
            activity_date=pl.col("timestamp").dt.date(),
            dollar_turnover=pl.col("last_trade_price") * pl.col("volume"),
        )
        .group_by("activity_date")
        .agg(volume=pl.col("volume").sum(), dollar_turnover=pl.col("dollar_turnover").sum())
    )
    adv_shares = float(daily["volume"].mean())
    adv_usd = float(daily["dollar_turnover"].mean())
    scaled = sym_data.with_columns(
        signed_participation_bps=pl.col("signed_volume") / adv_shares * 10_000
    )
    fit = estimate_kyle_lambda(
        price_changes=scaled["price_return_bps"].to_numpy(),
        signed_volume=scaled["signed_participation_bps"].to_numpy(),
    )
    return {
        "symbol": symbol,
        "lambda_participation": fit["lambda_"],
        "r_squared": fit["r_squared"],
        "std_err": fit["std_err"],
        "n_obs": fit["n_obs"],
        "adv_shares": adv_shares,
        "adv_usd": adv_usd,
    }


# %%
lambda_results = []
for symbol in nq_flow["symbol"].unique().sort().to_list():
    result = estimate_normalized_lambda(symbol, nq_flow)
    if result is not None:
        lambda_results.append(result)
lambda_df = pl.DataFrame(lambda_results).filter(
    pl.col("lambda_participation").is_not_null()
    & pl.col("lambda_participation").is_finite()
    & (pl.col("adv_usd") > 0)
)
if lambda_df.is_empty():
    raise ValueError("No valid normalized signed-flow regressions were estimated.")

lambda_df.select(
    "symbol",
    "lambda_participation",
    "r_squared",
    "n_obs",
    "adv_usd",
).sort("lambda_participation")

# %% tags=["results"]
median_lambda = float(lambda_df["lambda_participation"].median())
median_r2 = float(lambda_df["r_squared"].median())
negative_lambda_count = lambda_df.filter(pl.col("lambda_participation") <= 0).height
display(
    Markdown(
        f"**Association summary:** {len(lambda_df)} symbols were fitted, of which "
        f"{negative_lambda_count} produced a negative slope - a name whose price moved against "
        "the direction of its own order flow over the quarter, which is the opposite of what the "
        f"impact model describes. The median slope is {median_lambda:.3f} return bps per basis "
        f"point of signed participation. The median R-squared is {median_r2:.4f}: essentially "
        "none of the minute-by-minute variation in returns is explained by signed flow, whatever "
        "the slope."
    )
)

# %% [markdown]
# <a id="normalized-association-versus-dollar-liquidity"></a>
#
# ### 归一化关联与美元流动性
#
# 若订单流确如模型所示推动价格，那么相同参与率下，流动性更高的股票价格变动应更小；因此，美元成交额上升时，斜率应下降。两个变量都跨越多个数量级，所以回归对它们取以10为底的对数；此时直线表示幂律关系，斜率即其指数。
#
# 解读回归结果前需要说明两点。负斜率的对数无定义，因此拟合斜率为负的品种会被排除，且下方会报告其数量；按被解释变量的符号筛选会使剩余样本产生偏差。此外，拟合会根据自身协方差估计给出置信区间，本节重点解读该区间，因为即使斜率符号符合预期，只要其置信区间明显包含零，该结果就没有说服力。

# %%
lambda_cross = lambda_df.filter(pl.col("lambda_participation") > 0).to_pandas()
dropped_for_log = len(lambda_df) - len(lambda_cross)
if len(lambda_cross) < 4:
    raise ValueError("Too few positive normalized coefficients for cross-sectional inference.")

log_adv = np.log10(lambda_cross["adv_usd"].to_numpy())
log_lambda = np.log10(lambda_cross["lambda_participation"].to_numpy())
coefficients, covariance = np.polyfit(log_adv, log_lambda, 1, cov=True)
slope, intercept = coefficients
slope_se = float(np.sqrt(covariance[0, 0]))
slope_low, slope_high = slope - 1.96 * slope_se, slope + 1.96 * slope_se
fitted = intercept + slope * log_adv
r_squared_cross = 1 - np.sum((log_lambda - fitted) ** 2) / np.sum(
    (log_lambda - log_lambda.mean()) ** 2
)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.scatter(log_adv, log_lambda, color=COLORS["blue"], alpha=0.65, s=30)
x_line = np.linspace(log_adv.min(), log_adv.max(), 100)
ax.plot(x_line, intercept + slope * x_line, color=COLORS["amber"], linestyle="--")
ax.set_xlabel("log10(Average Daily Dollar Turnover)")
ax.set_ylabel("log10(Return bps per Signed-Participation bp)")
if slope_low <= 0 <= slope_high:
    slope_message = "Normalized flow does not resolve a liquidity gradient"
else:
    direction = "falls" if slope < 0 else "rises"
    slope_message = f"Normalized flow association {direction} with dollar liquidity"
add_message_title(
    ax,
    slope_message,
    subtitle="One point per symbol; dashed line is the least-squares fit through them",
)
show_with_alt(
    fig,
    "A scatter of the log slope against log average daily dollar turnover, one point per symbol, "
    "with a dashed least-squares line through it. The points form a wide cloud with no visible "
    "gradient, and the line is close to flat.",
)

# %% tags=["results"]
interval_reading = "excludes zero" if slope_low * slope_high > 0 else "includes zero"
display(
    Markdown(
        f"**Cross-sectional reading:** Taking logs drops {dropped_for_log} of the "
        f"{len(lambda_df)} symbols for a non-positive slope, leaving {len(lambda_cross)}. Across "
        f"those, the log-log slope is {slope:.2f} with a 95% interval from {slope_low:.2f} to "
        f"{slope_high:.2f}, which {interval_reading}, and the regression R-squared is "
        f"{r_squared_cross:.3f}. On this sample the more liquid stocks show no smaller response "
        "to signed flow than the less liquid ones."
    )
)

# %% [markdown]
# <a id="4-a-representative-symbol"></a>
#
# ## 4. 一个代表性品种
#
# 上方汇总数值是约百个回归结果的中位数，而中位数会隐藏单个回归的具体情况。下方绘制斜率最接近中位数的品种，每分钟一个点，直接展示关联强度。图中隐藏了两个坐标轴两端最极端的观测值，以便主体散点充满画面；上方每个拟合都使用了全部观测值。

# %%
rep_symbol = (
    lambda_df.with_columns(distance=(pl.col("lambda_participation") - median_lambda).abs())
    .sort("distance")
    .item(0, "symbol")
)
rep_row = lambda_df.filter(pl.col("symbol") == rep_symbol).row(0, named=True)
rep_data = nq_flow.filter(pl.col("symbol") == rep_symbol).with_columns(
    signed_participation_bps=pl.col("signed_volume") / rep_row["adv_shares"] * 10_000
)
x = rep_data["signed_participation_bps"].to_numpy()
y = rep_data["price_return_bps"].to_numpy()
clip = [PLOT_CLIP_QUANTILE, 1 - PLOT_CLIP_QUANTILE]
x_low, x_high = np.quantile(x, clip)
y_low, y_high = np.quantile(y, clip)
central = np.flatnonzero((x >= x_low) & (x <= x_high) & (y >= y_low) & (y <= y_high))
if len(central) == 0:
    raise ValueError(f"No finite central observations available for {rep_symbol}.")
plot_idx = np.random.choice(central, min(5_000, len(central)), replace=False)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.scatter(x[plot_idx], y[plot_idx], color=COLORS["blue"], alpha=0.15, s=8)
ax.axhline(0, color=COLORS["neutral"], linewidth=0.7)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.7)
ax.set_xlabel("Tick-Rule Signed Participation (bps of ADV)")
ax.set_ylabel("Same-Minute Return (bps)")
add_message_title(
    ax,
    f"{rep_symbol} minute returns scatter widely around its signed flow",
    subtitle="One point per minute; the outermost observations on each axis are hidden",
)
show_with_alt(
    fig,
    "A dense scatter of one stock's minute returns against its signed participation, centred on "
    "the origin. The cloud is roughly circular with a faint upward tilt, so knowing the minute's "
    "flow narrows the range of plausible returns very little.",
)

# %% [markdown]
# **解读**：这片散点展示了中位数 R-squared 接近零时的样子。无论拟合线斜率如何，知道某分钟的带符号订单流，都几乎不能缩小该分钟可能收益的范围，因此该系数不能用作价格柱级预测变量。它仍可用于价格冲击模型所需的用途——估计大量订单的平均成本；即使如此，因果顺序问题仍然存在：订单流和收益是在同一分钟内测量的。

# %% [markdown]
# <a id="5-intraday-volume-profile"></a>
#
# ## 5. 日内成交量分布
#
# 参与率是订单规模除以可用成交量，而成交量在一天中分布并不均匀。下方分布图展示了执行计划面对的成交量形态：在交易清淡时段交易相同股数，占该时段成交量的比例会更高，按模型计算的成本也会更高。
#
# 仅凭成交量分布无法决定何时交易。开盘时点差也最宽；与掌握信息的参与者交易时还会面临**逆向选择**——对手方知道你不知道的信息，成交后价格仍继续向不利方向变动——而其程度也会随时段变化。成交量决定参与率的分母，其他成本项则需单独检查。

# %%
nq_volume_profile = (
    nq_micro.filter(pl.col("volume") > 0)
    .with_columns(
        minute_of_day=(
            pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
            + pl.col("timestamp").dt.minute().cast(pl.Int32)
        ),
    )
    .group_by("minute_of_day")
    .agg(
        mean_volume=pl.col("volume").mean(),
        median_volume=pl.col("volume").median(),
    )
    .sort("minute_of_day")
)

trading_hours = nq_volume_profile.filter(
    (pl.col("minute_of_day") >= 570) & (pl.col("minute_of_day") < 960)
)
if trading_hours.is_empty():
    raise ValueError("No intraday volume profile available for the selected NASDAQ-100 sample.")

total_vol = trading_hours["mean_volume"].sum()
trading_hours = trading_hours.with_columns(
    vol_fraction=pl.col("mean_volume") / total_vol,
    time_label=(
        (pl.col("minute_of_day") // 60).cast(pl.String)
        + ":"
        + (pl.col("minute_of_day") % 60).cast(pl.String).str.zfill(2)
    ),
)

open_share = float(
    trading_hours.filter(pl.col("minute_of_day").is_between(570, 599))["vol_fraction"].sum()
)
close_share = float(
    trading_hours.filter(pl.col("minute_of_day").is_between(930, 959))["vol_fraction"].sum()
)
boundary_share = open_share + close_share

# %%
th_pd = trading_hours.to_pandas()

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.fill_between(th_pd["minute_of_day"], th_pd["vol_fraction"], color=COLORS["blue"], alpha=0.15)
ax.plot(th_pd["minute_of_day"], th_pd["vol_fraction"], color=COLORS["blue"], linewidth=1.5)
ax.axvspan(570, 600, color=COLORS["amber"], alpha=0.12)
ax.axvspan(930, 960, color=COLORS["amber"], alpha=0.12)
ax.set(xlabel="Time of Day", ylabel="Fraction of Regular-Session Volume")
add_message_title(
    ax,
    "Volume concentrates at both ends of the session",
    subtitle="Mean minute volume as a share of the session, averaged over the sample",
)

tick_times = [570, 600, 660, 720, 780, 840, 900, 960]
ax.set_xticks(tick_times, [f"{minute // 60}:{minute % 60:02d}" for minute in tick_times])

midday_idx = th_pd.loc[th_pd["minute_of_day"].between(700, 840), "vol_fraction"]
if len(midday_idx) > 0:
    ax.annotate(
        "A fixed order is a larger\nshare of a quieter hour",
        xy=(780, midday_idx.min()),
        xytext=(780, th_pd["vol_fraction"].max() * 0.22),
        arrowprops={"arrowstyle": "->", "color": COLORS["neutral"]},
        fontsize=9,
        ha="center",
    )

show_with_alt(
    fig,
    "The share of the session's volume traded in each minute, from the open to the close. The "
    "curve is highest in the first minutes, falls through the morning to a flat midday trough, "
    "and climbs steeply into the close, giving the familiar U shape.",
)

# %% tags=["results"]
display(
    Markdown(
        f"**Volume reading:** The first thirty minutes of the session carry {open_share:.1%} of "
        f"its volume and the last thirty carry {close_share:.1%}, so {boundary_share:.1%} of the "
        "day's trading happens in a sixth of its minutes. An order worked evenly through the day "
        "therefore takes a much larger share of the midday volume than of the volume at either "
        "end, which is the observation the next notebook's execution schedules are built on."
    )
)

# %% [markdown]
# <a id="6-bounded-capacity-scenarios"></a>
#
# ## 6. 有界容量场景
#
# 策略容量是自身交易成本恰好等于策略收益时的规模。管理更多资本意味着增加每项品种的交易量，从而提高参与率和价格冲击，直到价格冲击达到毛收益。计算这一数值所需的内容现已齐备：上方已设定每次再平衡的毛收益及所需换手率，并给出了价格冲击模型及其系数假设。
#
# 该分析只适用于成交量能够换算为美元金额的四个市场，并假设策略按各品种成交量比例分配交易，因此所有品种的参与率相同，分母为整个投资范围的每日美元成交总额。

# %%
capacity_markets = ["Crypto Perps", "CME Futures", "S&P 500 Equities", "NASDAQ-100"]
capacity_rows = []
for name in capacity_markets:
    df = daily_stats[name]
    entity_col = entity_cols[name]
    per_entity = (
        df.filter(pl.col("daily_turnover_usd").is_not_null())
        .group_by(entity_col)
        .agg(mean_daily_turnover_usd=pl.col("daily_turnover_usd").mean())
    )
    capacity_rows.append(
        {
            "market": name,
            "entities": len(per_entity),
            "total_addv_usd": float(per_entity["mean_daily_turnover_usd"].sum()),
            "median_daily_sigma": float(df["sigma"].drop_nulls().median()),
            "eta_assumption": ETA_SCENARIO[name],
        }
    )

capacity_df = pl.DataFrame(capacity_rows)
capacity_df

# %%
unsupported_capacity = pl.DataFrame(
    {
        "market": ["ETFs", "FX Pairs"],
        "reason_excluded": [
            "Adjusted prices cannot be paired with observed shares for historical USD turnover",
            "OANDA volume is tick activity, not traded currency or dollar notional",
        ],
    }
)
unsupported_capacity

# %% [markdown]
# <a id="scenario-bounds"></a>
#
# ### 场景边界
#
# 这里得到两个容量数值，它们回答的问题不同。第一个是策略参与率达到设置中声明上限时的资本规模；超过该点后，平方根模型就被外推到远超其拟合订单范围的区域，因此曲线会停止。第二个是价格冲击等于毛收益、策略净收益为零时的资本规模；只有该点位于参与率上限以内时，它才存在。

# %%
capacity_summary_rows = []
for row in capacity_df.iter_rows(named=True):
    max_aum = row["total_addv_usd"] * MAX_FEASIBLE_PARTICIPATION / TURNOVER_PER_REBALANCE
    breakeven_participation = (
        GROSS_ALPHA_BPS / (row["median_daily_sigma"] * row["eta_assumption"] * 10_000)
    ) ** 2
    break_even_aum = (
        breakeven_participation * row["total_addv_usd"] / TURNOVER_PER_REBALANCE
        if breakeven_participation <= MAX_FEASIBLE_PARTICIPATION
        else None
    )
    capacity_summary_rows.append(
        {
            **row,
            "max_aum_at_participation_bound": max_aum,
            "break_even_aum_within_bound": break_even_aum,
        }
    )

capacity_summary = pl.DataFrame(capacity_summary_rows)
capacity_summary

# %% [markdown]
# <a id="capacity-curve-helper"></a>
#
# ### 容量曲线辅助函数


# %%
def capacity_curve(row: dict, aum_grid: np.ndarray) -> np.ndarray:
    """按 AUM 网格返回每次再平衡的净 alpha；超过参与率上限的部分留空。"""
    participation = aum_grid * TURNOVER_PER_REBALANCE / row["total_addv_usd"]
    feasible = participation <= MAX_FEASIBLE_PARTICIPATION
    impact_bps = row["median_daily_sigma"] * row["eta_assumption"] * np.sqrt(participation) * 10_000
    return np.where(feasible, GROSS_ALPHA_BPS - impact_bps, np.nan)


# %%
max_scenario_aum = float(capacity_summary["max_aum_at_participation_bound"].max())
aum_range = np.logspace(5, np.log10(max_scenario_aum * 1.15), 160)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
for row in capacity_summary.iter_rows(named=True):
    net_alpha = capacity_curve(row, aum_range)
    color = market_colors[row["market"]]
    ax.plot(aum_range / 1e6, net_alpha, color=color, label=row["market"])
    endpoint_net = GROSS_ALPHA_BPS - (
        row["median_daily_sigma"]
        * row["eta_assumption"]
        * np.sqrt(MAX_FEASIBLE_PARTICIPATION)
        * 10_000
    )
    ax.scatter(
        row["max_aum_at_participation_bound"] / 1e6,
        endpoint_net,
        color=color,
        s=25,
    )

ax.axhline(0, color=COLORS["neutral"], linewidth=0.7)
ax.set_xscale("log")
ax.set_xlabel("Scenario AUM ($M)")
ax.set_ylabel("Net Alpha (bps per rebalance)")
add_message_title(
    ax,
    "Net return falls with capital, and the deeper market falls slower",
    subtitle="Gross return, turnover and participation ceiling as declared above; dots end each curve",
)
ax.legend(loc="lower left", fontsize=9)
show_with_alt(
    fig,
    "Four downward-sloping curves of net return per rebalance against scenario capital on a log "
    "axis, one per market, each ending in a dot at the participation ceiling. The curves are "
    "separated by orders of magnitude of capital, with CME futures furthest right.",
)

# %% tags=["results"]
capacity_reading = ", ".join(
    f"{row['market']} {row['max_aum_at_participation_bound'] / 1e9:,.1f}bn"
    for row in capacity_summary.sort("max_aum_at_participation_bound").iter_rows(named=True)
)
display(
    Markdown(
        f"**Capacity reading:** At the declared participation ceiling the four curves end at "
        f"{capacity_reading} of scenario capital. The ordering follows total daily dollar volume, "
        "and every level moves proportionally with the coefficient that was assumed rather than "
        "measured, so the ranking is better founded than the levels."
    )
)

# %% [markdown]
# <a id="7-normalize-before-comparing-model-shapes"></a>
#
# ## 7. 比较模型形状前先归一化
#
# 回测若将平方根价格冲击模型替换为线性模型，会同时改变两件事：成本曲线的形状以及缩放曲线的系数。此时直接比较结果，无法判断哪种曲线形状更合适。
#
# 在一个参考参与率下令两个模型相等，即可消除尺度差异，使二者之间只剩形状差异。曲线形状决定模型会在哪一端的订单规模上更悲观：低于参考点时，平方根模型估计的成本高于线性模型；高于参考点时则更低。先按典型订单规模校准、再将回测用于大得多的订单时，这种差异就会显现。

# %%
etf_scenario = scenario_df.filter(pl.col("market") == "ETFs").row(0, named=True)
participation_grid = np.logspace(-3, -1, 120)
sqrt_impact = (
    etf_scenario["median_daily_sigma"]
    * etf_scenario["eta_assumption"]
    * np.sqrt(participation_grid)
)
reference_impact = (
    etf_scenario["median_daily_sigma"]
    * etf_scenario["eta_assumption"]
    * np.sqrt(MODEL_REFERENCE_PARTICIPATION)
)
linear_coefficient = reference_impact / MODEL_REFERENCE_PARTICIPATION
linear_impact = linear_coefficient * participation_grid

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
ax.axhline(0, color=COLORS["neutral"], linewidth=1.0, label="NoImpact")
ax.plot(
    participation_grid * 100,
    linear_impact * 10_000,
    color=COLORS["amber"],
    label="Linear",
)
ax.plot(
    participation_grid * 100,
    sqrt_impact * 10_000,
    color=COLORS["blue"],
    label="Square-root",
)
ax.axvline(
    MODEL_REFERENCE_PARTICIPATION * 100, color=COLORS["silver_muted"], linestyle="--", linewidth=1
)
ax.set_xscale("log")
ax.set_xlabel("Participation Rate (%)")
ax.set_ylabel("Modeled Impact (bps)")
add_message_title(
    ax,
    "The two models diverge on both sides of the point where they agree",
    subtitle="ETF scenario; the dashed line marks the reference participation they are matched at",
)
ax.legend()
show_with_alt(
    fig,
    "Two impact curves against participation on a log axis, crossing at the dashed reference line. "
    "The square-root curve is above the linear one to the left of it and below it to the right, "
    "and the gap widens in both directions.",
)

# %% tags=["results"]
display(
    Markdown(
        f"**Shape reading:** Both models charge {reference_impact * 10_000:.2f} bps at the "
        f"{MODEL_REFERENCE_PARTICIPATION:.0%} reference. At {participation_grid[0]:.1%} "
        f"participation the linear model charges {linear_impact[0] * 10_000:.2f} bps against the "
        f"square root's {sqrt_impact[0] * 10_000:.2f}; at {participation_grid[-1]:.0%} it charges "
        f"{linear_impact[-1] * 10_000:.2f} against {sqrt_impact[-1] * 10_000:.2f}. Choosing the "
        "linear model understates the cost of small orders and overstates the cost of large ones."
    )
)

# %% [markdown]
# <a id="8-where-market-stress-enters-the-model"></a>
#
# ## 8. 市场压力如何进入模型
#
# 在 $I = \sigma \cdot \eta \cdot \sqrt{Q/V}$ 中，只有 $\sigma$ 是市场状态变量。市场承压时，即使策略维持相同参与率，波动率上升也会令其支付更高成本；即使市场深度和模型系数完全没有变化，模型仍会给出这一结果。
#
# 本节单独考察这一影响渠道。系数保持为第2节设定的 ETF 数值，参与率保持为参考值，因此四个柱之间唯一变化的是各分组日期的波动率中位数。分组边界按 VIX 全历史四分位数确定，因此它描述的是已发生情况，而非策略当时可以应用的规则。

# %%
macro = load_macro(series=["vixcls"])
vix = (
    macro.select(
        pl.col("timestamp").cast(pl.Date),
        pl.col("vixcls").alias("vix"),
    )
    .filter(pl.col("vix").is_not_null())
    .sort("timestamp")
)

vix_q25, vix_q50, vix_q75 = (
    vix["vix"].quantile(0.25),
    vix["vix"].quantile(0.5),
    vix["vix"].quantile(0.75),
)

# %%
etf_vix = (
    daily_stats["ETFs"]
    .join(vix, on="timestamp", how="inner")
    .with_columns(
        vix_regime=pl.when(pl.col("vix") < vix_q25)
        .then(pl.lit("Q1 (Low)"))
        .when(pl.col("vix") < vix_q50)
        .then(pl.lit("Q2"))
        .when(pl.col("vix") < vix_q75)
        .then(pl.lit("Q3"))
        .otherwise(pl.lit("Q4 (High)")),
    )
)

eta_base = ETA_SCENARIO["ETFs"]

# %% [markdown]
# <a id="regime-specific-impact-helper"></a>
#
# ### 分状态价格冲击辅助函数


# %%
def regime_impact_row(regime: str) -> dict:
    """根据某个 VIX 分组的波动率中位数，按参考参与率计算模型价格冲击。"""
    subset = etf_vix.filter(
        (pl.col("vix_regime") == regime)
        & pl.col("ret").is_not_null()
        & pl.col("sigma").is_not_null()
        & (pl.col("sigma") > 0)
    )
    med_sigma = subset["sigma"].median()
    if med_sigma is None:
        return {
            "regime": regime,
            "median_daily_sigma": np.nan,
            "impact_ref_bps": np.nan,
            "observations": len(subset),
        }
    impact_ref = med_sigma * eta_base * np.sqrt(MODEL_REFERENCE_PARTICIPATION) * 10_000
    return {
        "regime": regime,
        "median_daily_sigma": med_sigma,
        "impact_ref_bps": impact_ref,
        "observations": len(subset),
    }


# %%
regimes = ["Q1 (Low)", "Q2", "Q3", "Q4 (High)"]
regime_df = pl.DataFrame([regime_impact_row(regime) for regime in regimes])
if (
    regime_df["impact_ref_bps"].null_count()
    or not np.isfinite(regime_df["impact_ref_bps"].to_numpy()).all()
):
    raise ValueError("Every VIX bucket needs a finite modeled impact estimate")

regime_df

# %% [markdown]
# 解读柱状图时要注意：柱高是模型输出，并非该状态下实际交易成本的测量值。它回答的是“如果只有波动率变化，同一笔订单的成本会增加多少”；若要回答“实际成本增加了多少”，则需要这些日期的执行记录，而第2节已经说明此处缺少这类数据。

# %%
impacts = regime_df["impact_ref_bps"].to_numpy()
impact_ratio = impacts[-1] / impacts[0]

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
colors = [COLORS["blue"], COLORS["slate"], COLORS["amber"], COLORS["copper"]]
ax.bar(regimes, impacts, color=colors)
ax.set_ylabel("Modeled impact at the reference participation (bps)")
ax.set_xlabel("VIX quartile, boundaries set on the whole history")
add_message_title(
    ax,
    "Rising volatility alone raises modeled impact substantially",
    subtitle="Coefficient and participation held fixed, so only median volatility differs",
)

show_with_alt(
    fig,
    "Four bars of modeled impact, one per VIX quartile, rising from the calmest to the most "
    "stressed. The most stressed bar is roughly twice the height of the calmest.",
)

# %% tags=["results"]
display(
    Markdown(
        f"**Retrospective reading:** With the coefficient fixed at {eta_base:.2f}, modeled impact "
        f"at the reference participation rises from {impacts[0]:.2f} bps in the calmest VIX "
        f"quartile to {impacts[-1]:.2f} bps in the most stressed, a factor of "
        f"{impact_ratio:.2f}. Every part of that comes from the volatility term."
    )
)

# %% tags=["results"]
low_scenario = scenario_df.sort("impact_ref_bps").row(0, named=True)
high_scenario = scenario_df.sort("impact_ref_bps").row(-1, named=True)
display(
    Markdown(
        f"At the reference participation the six scenarios span "
        f"{low_scenario['impact_ref_bps']:.2f} bps for {low_scenario['market']} to "
        f"{high_scenario['impact_ref_bps']:.2f} bps for {high_scenario['market']}. Across "
        f"{len(lambda_df)} minute-level regressions the median slope is {median_lambda:.3f} "
        f"return bps per basis point of signed participation at a median R-squared of "
        f"{median_r2:.4f}, and the cross-sectional slope against dollar turnover is {slope:.2f} "
        f"with a 95% interval from {slope_low:.2f} to {slope_high:.2f}. The first and last thirty "
        f"minutes of the session carry {boundary_share:.1%} of its volume."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **使用成本模型前，先弄清哪些输入可以测量。** 波动率、成交量和订单规模可以从市场数据中获取，价格冲击系数则不能：它取决于自己的订单实际支付成本与决定发送订单时价格的关系。没有自己的执行记录，无论将系数写得多精确，它仍然只是一个假设。
#
# 2. **在同一时间段测量的两个量，不能证明其中一个导致了另一个。** 同一分钟内的带符号订单流和收益会同时变化，而该分钟到来的消息可能同时导致两者变化。要区分暂时冲击和永久冲击，需要知道订单停止后发生了什么；分钟线不包含这些数据。
#
# 3. **解读横截面斜率时，应同时查看其置信区间，并检查拟合时排除了哪些样本。** 如果区间包含零，即使斜率符号符合理论预期，也不能作为证据；对系数取对数会悄悄排除所有估计值为负的品种。应在斜率旁报告这些品种的数量。
#
# 4. **稳健拟合与 R-squared 衡量的是不同标准。** Huber 回归限制极端观测值的影响，因此拟合线不以平方误差最小为目标，旁边的 R-squared 可能为负。应将其视为估计器的特性，而非拟合出错；不要为了让数值更好看而改用最小二乘。
#
# 5. **根据实际交易时段的成交量计算参与率。** 成交量集中在开盘和收盘，因此同一订单在午间时段占成交量的比例会远高于按日均成交量推算的比例。使用日成交量构建的成本估计，会低估订单在日内清淡时段执行所需支付的成本。
#
# 6. **比较成本模型形状前，先在参考点上将它们对齐。** 系数不同的线性模型和平方根模型会同时存在两方面差异。选定一个点令两者相等，剩下的差异才是曲线形状；这决定了基于普通订单校准的模型对大订单是过于乐观还是过于悲观。
#
# 7. **说明容量数值所依据的资本规模、换手率和参与率上限。** 容量不是市场固有属性，而是给定毛收益与模型成本相等时的规模；改变这三个输入中的任意一项，都会改变容量。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 价格冲击系数是设定值，而非估计值。本 notebook 中所有冲击和容量水平都与系数成正比，因此相对排序比具体水平更有依据。
# - 分钟级回归只覆盖一个市场的一个季度。波动率及订单流与收益之间的关系都会随时期变化。
# - 交易方向由 tick rule 推断；该规则会误分类发生在点差内部或买卖价位上的交易。分钟若被误分类，其订单流就会以错误符号进入回归。
# - 波动率和成交量窗口都截至所描述的当日，因此它们总结的是样本，而非策略当日上午能够获得的信息。
# - 容量分析假设交易按各品种美元成交量比例分布，且参与率处处相同。若策略集中交易少数品种，其实际容量会远早于曲线所示水平触顶。
# - 参与率上限将平方根模型外推到远超其拟合订单规模的范围。曲线终点是人为设定的边界，并非测量结果。
#
# **下一步：**`04_vwap_twap_execution` 将构建执行计划，按照此处展示的成交量分布分散执行订单。
#
# **书中对应内容：**第18章第18.3节、第18.4节和第18.8节。
