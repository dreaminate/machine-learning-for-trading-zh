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
# <a id="cost-taxonomy-and-fee-schedules"></a>
#
# # 交易成本分类与费率表
#
# **Docker 镜像**：`ml4t`
#
# 交易成本按交易场所采用的单位收取：每股若干美分、每张合约若干美元、以货币对本身报价的点差，或名义金额的一定比例。本 notebook 读取六个市场的日线和公开费率表，保留各数量的原始计量单位，只在有依据时才进行换算，随后计算策略需要取得多少毛收益才能覆盖这些成本。
#
# 一个基点（bp）是百分之一百分点，也是本章几乎所有成本使用的计量单位：$1,000,000 订单的10个基点等于$1,000。
#
# **学习目标：**
# - 根据现有价格序列实际测量的内容，判断市场日成交量能否换算为每日成交金额
# - 阅读公开费率表，并指出将费率转化为可从收益中扣除的数值还需要哪些交易细节
# - 判断佣金、点差和价格冲击中哪一项占订单成本最大，并分析订单规模增大时结论如何变化
# - 根据交易频率和每轮交易成本，计算策略仅为支付交易费用所需的年度毛收益
# - 将卖空借股成本也计入同一收益门槛
#
# **书中对应内容：**第18章第18.1节和第18.2节
#
# **前置条件：**能够访问本节涉及的六个 OHLCV 数据集和案例研究的 `config/setup.yaml` 文件。

# %%
"""按计量单位分类交易成本和费率表，以便进行场景分析。"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import yaml
from _cost_analysis import breakeven_alpha
from IPython.display import Markdown, display
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from data import (
    load_cme_futures,
    load_crypto_perps,
    load_etfs,
    load_fx_pairs,
    load_sp500_daily_bars,
    load_us_equities,
)
from utils.paths import REPO_ROOT, get_case_study_source_dir
from utils.style import COLORS, add_message_title, ml4t_palette, show_with_alt

# %% tags=["parameters"]
# 0 表示所有品种。
MAX_SYMBOLS = 0
SOURCE_CHECK_DATE = "2026-07-21"

# %% [markdown]
# <a id="1-liquidity-has-units"></a>
#
# ## 1. 流动性有计量单位
#
# 日均成交量（ADV）是每日成交单位数量的平均值，且单位随市场而异：股票市场按股、期货按合约、加密永续合约按基础资产数量；本节使用的外汇数据则按价格更新次数计数，而非成交金额。只有当成交量和价格描述的是同一笔交易时，两者相乘才表示成交金额。这一换算适用于股票和加密货币面板；对期货，应用合约价格乘数后也适用；对 ETF 和外汇则不成立，原因将在各自章节中说明。因此，这两类市场保留原始单位报告。
#
# `MAX_SYMBOLS` 限制从每个面板读取的品种数量，并按字母顺序选取，确保选择结果不依赖数据内容。设为0时使用所有品种；调低数值可缩短运行时间。


# %%
def limit_symbols(df: pl.DataFrame, symbol_col: str) -> pl.DataFrame:
    """保留按字母顺序排列的前 MAX_SYMBOLS 个品种；设为0时保留全部品种。"""
    if MAX_SYMBOLS <= 0:
        return df
    symbols = df.select(symbol_col).unique().sort(symbol_col).head(MAX_SYMBOLS)
    return df.join(symbols, on=symbol_col, how="semi")


# %% [markdown]
# <a id="daily-dollar-turnover-summary"></a>
#
# ### 每日成交金额汇总
#
# 此辅助函数的每个输入都已按日整理，并包含有依据的成交金额列。输出保留各自的观测窗口，以便读者看出不同市场的数据是否来自同期。


# %%
def summarize_dollar_turnover(
    df: pl.DataFrame,
    symbol_col: str,
    date_col: str,
    asset_class: str,
) -> pl.DataFrame:
    """按品种汇总预先计算的每日美元成交金额列。"""
    return (
        df.group_by(symbol_col)
        .agg(
            adv_usd=pl.col("daily_turnover_usd").mean(),
            coverage_start=pl.col(date_col).min().cast(pl.Date),
            coverage_end=pl.col(date_col).max().cast(pl.Date),
        )
        .rename({symbol_col: "symbol"})
        .with_columns(asset_class=pl.lit(asset_class))
        .select("symbol", "asset_class", "adv_usd", "coverage_start", "coverage_end")
    )


# %% [markdown]
# <a id="equity-dollar-turnover"></a>
#
# ### 股票成交金额
#
# 每日成交股数乘以实际成交收盘价，可近似得到每日成交金额。这两个面板分别保留各自的来源观测窗口。

# %%
adv_records = []
for asset_class, frame in {
    "US Equities": limit_symbols(load_us_equities(), "symbol"),
    "S&P 500 Equities": limit_symbols(load_sp500_daily_bars(), "symbol"),
}.items():
    daily = frame.with_columns(daily_turnover_usd=pl.col("close") * pl.col("volume"))
    adv_records.append(summarize_dollar_turnover(daily, "symbol", "timestamp", asset_class))

# %% [markdown]
# <a id="crypto-daily-quote-turnover"></a>
#
# ### 加密货币每日计价金额
#
# Binance 成交量按基础资产数量计。数据加载器每日返回三根与资金费时间对齐的价格柱，因此应先按 UTC 日期汇总计价货币成交额，再计算 ADV。

# %%
crypto = limit_symbols(load_crypto_perps(frequency="8h"), "symbol")
crypto_daily = (
    crypto.with_columns(
        activity_date=pl.col("timestamp").dt.date(),
        bar_turnover_usd=pl.col("close") * pl.col("volume"),
    )
    .group_by("symbol", "activity_date")
    .agg(daily_turnover_usd=pl.col("bar_turnover_usd").sum())
)
adv_records.append(
    summarize_dollar_turnover(
        crypto_daily,
        "symbol",
        "activity_date",
        "Crypto Perpetuals",
    )
)

# %% [markdown]
# <a id="cme-contract-notional-turnover"></a>
#
# ### CME 合约名义成交额
#
# 期货成交量按合约数计。价格乘数由最小变动价位价值除以最小变动价位大小得到，与回测中的合约规格一致。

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

cme = limit_symbols(load_cme_futures(tenors=[0]), "product").join(
    multiplier_df,
    on="product",
    how="left",
)
missing_multipliers = cme.filter(pl.col("price_multiplier").is_null())["product"].unique().to_list()
if missing_multipliers:
    raise ValueError(f"Missing CME multipliers for: {sorted(missing_multipliers)}")

cme = cme.with_columns(
    daily_turnover_usd=pl.col("volume") * pl.col("raw_close") * pl.col("price_multiplier")
)
adv_records.append(summarize_dollar_turnover(cme, "product", "session_date", "CME Futures"))

all_adv = pl.concat(adv_records)

# %% [markdown]
# <a id="etf-share-activity"></a>
#
# ### ETF 股份交易量
#
# Yahoo 同时提供复权后的 OHLC 和观测到的成交股数。若没有原始历史收盘价或复权因子，将这两个字段相乘无法还原当时的成交名义金额。因此，ETF 活动仍以原始的每日成交股数报告。

# %%
etfs = limit_symbols(load_etfs(), "symbol")
etf_activity = (
    etfs.group_by("symbol")
    .agg(
        mean_daily_shares=pl.col("volume").mean(),
        coverage_start=pl.col("timestamp").min().cast(pl.Date),
        coverage_end=pl.col("timestamp").max().cast(pl.Date),
    )
    .sort("mean_daily_shares", descending=True)
)
etf_activity

# %% [markdown]
# <a id="fx-tick-activity"></a>
#
# ### 外汇报价更新活动
#
# OANDA 的日成交量统计的是价格更新次数，而不是交易货币数量。它可以描述该数据集内的活动程度，但不能与美元计价的 ADV 共用同一坐标轴。

# %%
fx = limit_symbols(load_fx_pairs(frequency="daily"), "symbol")
fx_activity = (
    fx.group_by("symbol")
    .agg(
        mean_daily_ticks=pl.col("volume").mean(),
        coverage_start=pl.col("timestamp").min().cast(pl.Date),
        coverage_end=pl.col("timestamp").max().cast(pl.Date),
    )
    .sort("mean_daily_ticks", descending=True)
)
fx_activity

# %% [markdown]
# <a id="comparable-dollar-turnover-summary"></a>
#
# ### 可比较的成交金额汇总

# %%
adv_summary = (
    all_adv.group_by("asset_class")
    .agg(
        n_symbols=pl.col("symbol").n_unique(),
        median_adv_usd=pl.col("adv_usd").median(),
        p25_adv_usd=pl.col("adv_usd").quantile(0.25),
        p75_adv_usd=pl.col("adv_usd").quantile(0.75),
        coverage_start=pl.col("coverage_start").min(),
        coverage_end=pl.col("coverage_end").max(),
    )
    .sort("median_adv_usd", descending=True)
)
adv_summary

# %% [markdown]
# <a id="dollar-turnover-distribution"></a>
#
# ### 成交金额分布

# %%
adv_pd = all_adv.filter(pl.col("adv_usd") > 0).to_pandas()
adv_pd["log_adv_usd"] = np.log10(adv_pd["adv_usd"])

order = (
    all_adv.group_by("asset_class")
    .agg(pl.col("adv_usd").median())
    .sort("adv_usd", descending=True)["asset_class"]
    .to_list()
)

fig, ax = plt.subplots(figsize=(9, 5.5))
sns.violinplot(
    data=adv_pd,
    x="asset_class",
    y="log_adv_usd",
    order=order,
    ax=ax,
    inner="quartile",
    cut=0,
    color=COLORS["blue"],
)
ax.set_ylabel("Average daily dollar turnover (log₁₀ USD)")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=15)
for label in ax.get_xticklabels():
    label.set_horizontalalignment("right")

for val, label in [(6, "$1M"), (7, "$10M"), (8, "$100M"), (9, "$1B")]:
    ax.axhline(val, color=COLORS["neutral"], linestyle=":", alpha=0.3)
    ax.text(len(order) - 0.5, val + 0.05, label, fontsize=8, alpha=0.5)

add_message_title(
    ax,
    "Average daily dollar turnover by market",
    subtitle="Instrument-level mean daily turnover; distributions shown on a log scale",
    source="ML4T datasets; each market retains its source coverage window",
)
show_with_alt(
    fig,
    "Violin plots of average daily dollar turnover per instrument, one violin per market, on "
    "a log scale. CME futures sit highest and tightest, US equities lowest and by far the "
    "widest; the markets in between overlap heavily.",
)

# %% tags=["results"]
highest_turnover_market = adv_summary.row(0, named=True)
display(
    Markdown(
        f"**Reading the chart:** {highest_turnover_market['asset_class']} has the highest "
        f"median daily dollar turnover in this sample. The comparison is descriptive, not a "
        f"capacity estimate, because coverage ranges from "
        f"{adv_summary['coverage_start'].min()} to {adv_summary['coverage_end'].max()}. "
        "ETFs remain separate because adjusted prices cannot be paired with observed share "
        "volume for historical notional; FX remains separate because tick volume has no "
        "dollar-notional conversion."
    )
)

# %% [markdown]
# <a id="2-exchange-fee-schedules"></a>
#
# ## 2. 交易所费率表
#
# 各类费用采用不同的计费基数：股票按股、期货和期权按合约、外汇通过浮动点差计费、加密货币按名义金额计费。表格保留各自的计费单位，并将来源明确的费率与案例假设分开。

# %% [markdown]
# <a id="one-row-per-published-rate"></a>
#
# ### 每项公开费率占一行
#
# 每行记录交易场所、适用的品种、场所公布的费率、该数值的可靠程度及其来源。费率以文本存储，避免误将按股收费和按合约收费相加。


# %%
def fee_evidence_row(
    venue: str,
    instrument: str,
    rate: str,
    status: str,
    source: str,
) -> dict:
    """创建一条带来源日期的费率记录，不转换其计费单位。"""
    return {
        "venue": venue,
        "instrument": instrument,
        "rate": rate,
        "status": status,
        "source": source,
    }


# %%
fee_source_urls = {
    "IBKR stocks": "https://www.interactivebrokers.com/en/pricing/commissions-stocks.php",
    "IBKR commissions": "https://www.interactivebrokers.com/en/pricing/commissions-home.php?menu=A",
    "NFA assessment FAQ": "https://www.nfa.futures.org/faqs/members/nfa-assessment-fees.html",
    "CME fee finder": "https://www.cmegroup.com/company/clearing-fees/fee-finder.html",
    "OANDA pricing": "https://www.oanda.com/us-en/trading/our-pricing/",
    "crypto setup.yaml": "case_studies/crypto_perps_funding/config/setup.yaml",
}

# %% [markdown]
# 前几行是官方费率表中明确标注日期的数值。

# %%
fee_rows = [
    fee_evidence_row(
        "IBKR", "US stocks, Pro Tiered first tier", "USD 0.0035/share", "official", "IBKR stocks"
    ),
    fee_evidence_row("IBKR", "US stocks, Pro Fixed", "USD 0.005/share", "official", "IBKR stocks"),
    fee_evidence_row(
        "IBKR", "US options, Pro Fixed", "USD 0.65/contract", "official", "IBKR commissions"
    ),
    fee_evidence_row(
        "NFA",
        "Futures assessment",
        "USD 0.01/contract/side",
        "effective 2026-07-01",
        "NFA assessment FAQ",
    ),
]

# %% [markdown]
# 浮动费率保留其原有适用条件。由于 Binance 公开费率页面因账户而异，此处仍将其作为案例假设。

# %%
fee_rows.extend(
    [
        fee_evidence_row(
            "CME",
            "Futures exchange fee",
            "Product and account specific",
            "official fee finder",
            "CME fee finder",
        ),
        fee_evidence_row(
            "OANDA",
            "Spot FX spread-only plan",
            "Pair- and market-dependent",
            "official description",
            "OANDA pricing",
        ),
        fee_evidence_row(
            "Binance USDT-M",
            "Perpetual taker example",
            "Account-tier dependent; see case-study configuration",
            "case-study assumption",
            "crypto setup.yaml",
        ),
    ]
)
fee_schedule_df = pl.DataFrame(fee_rows).with_columns(
    source_url=pl.col("source").replace_strict(fee_source_urls),
    source_checked=pl.lit(SOURCE_CHECK_DATE),
)
fee_schedule_df

# %% [markdown]
# **解读：**仅知道订单的美元金额，还不足以将这些费率放到同一坐标轴上。按股收费需要股价，才能换算为名义金额的比例；按合约收费需要期货价格或期权权利金，以及合约乘数。外汇通过点差收费，因此需要实际报价的点差；加密货币费率则取决于账户费率等级。这些都是交易细节，下一节将通过列出具体场景补充这些信息。

# %% [markdown]
# <a id="3-which-cost-component-is-largest"></a>
#
# ## 3. 哪项成本组成部分最大
#
# 一笔订单的成本分为三部分。**佣金**是经纪商和交易场所收取的费用。**点差**是当前最高买价与最低卖价之间的差额，立即成交的订单会承担其中的一半。**价格冲击**是订单消耗挂单流动性后自身造成的价格变化；与前两项不同，它会随订单规模增大。
#
# 下方每个场景为每个市场设定五个数值：以基点计的佣金和半点差、市场日波动率 `sigma`、日均美元成交金额 `adv_usd`，以及缩放价格冲击模型的系数 `impact_eta`。这些是便于说明、用于覆盖市场合理范围的整数近似值，并非根据上方加载的数据拟合得到的估计；本节结论只适用于此处列出的参数。

# %%
cost_params = {
    "ETFs": {
        "commission_bps": 1.0,
        "spread_bps": 3.0,
        "impact_eta": 0.05,
        "sigma": 0.015,
        "adv_usd": 5e8,
    },
    "Crypto Perps": {
        "commission_bps": 4.0,
        "spread_bps": 2.0,
        "impact_eta": 0.03,
        "sigma": 0.04,
        "adv_usd": 1e9,
    },
    "CME Futures": {
        "commission_bps": 1.5,
        "spread_bps": 1.5,
        "impact_eta": 0.04,
        "sigma": 0.01,
        "adv_usd": 2e9,
    },
    "FX Pairs": {
        "commission_bps": 0.0,
        "spread_bps": 2.0,
        "impact_eta": 0.02,
        "sigma": 0.005,
        "adv_usd": 5e9,
    },
}

# %% [markdown]
# 股票场景沿用同一组示例参数网格。

# %%
cost_params |= {
    "S&P 500": {
        "commission_bps": 1.0,
        "spread_bps": 2.0,
        "impact_eta": 0.05,
        "sigma": 0.015,
        "adv_usd": 1e8,
    },
    "US Equities": {
        "commission_bps": 1.0,
        "spread_bps": 8.0,
        "impact_eta": 0.10,
        "sigma": 0.025,
        "adv_usd": 5e6,
    },
}

scenario_df = pl.DataFrame(
    [{"asset_class": asset, **params} for asset, params in cost_params.items()]
).sort("asset_class")
scenario_df

# %% [markdown]
# <a id="component-calculator"></a>
#
# ### 成本组成计算器
#
# 在此模型中，佣金和点差不取决于订单规模，因此按给定费率直接计入；价格冲击则不同。第18.4节推导的平方根定律（`03_market_impact_calibration` 会根据数据拟合该模型）表明，订单造成的价格变化随其占日成交量比例的平方根增长：
#
# $$\text{impact} = \eta \, \sigma \sqrt{\frac{Q}{\text{ADV}}}$$
#
# 其中，$Q$ 是订单的美元金额，ADV 是日均美元成交金额，$\sigma$ 是日波动率。乘以10,000即可将结果换算为基点。正因为采用平方根，哪项成本最大取决于订单规模：订单翻倍时，价格冲击增加不到一倍；订单扩大100倍时，每美元成交金额仍要承担10倍的价格冲击。


# %%
def cost_components(size: float, params: dict) -> dict:
    """以基点计算佣金、点差和平方根价格冲击。"""
    participation = size / params["adv_usd"]
    impact = params["impact_eta"] * params["sigma"] * np.sqrt(participation) * 10_000
    return {
        "Commission": params["commission_bps"],
        "Spread": params["spread_bps"],
        "Impact": impact,
    }


# %%
def dominant_component_label(costs: dict[str, float]) -> str:
    """指出占比最大的成本组成部分，或所有并列最大的部分。"""
    largest = max(costs.values())
    leaders = [name for name, value in costs.items() if np.isclose(value, largest)]
    return " + ".join(leaders)


# %% [markdown]
# <a id="map-the-dominant-cost-component-by-trade-size"></a>
#
# ### 按交易规模绘制主导成本组成

# %%
dominance_rows = []
size_labels = ["$10K", "$100K", "$1M", "$10M", "$100M"]
size_values = [1e4, 1e5, 1e6, 1e7, 1e8]

for asset, params in cost_params.items():
    for size, label in zip(size_values, size_labels, strict=False):
        costs = cost_components(size, params)
        dominant = dominant_component_label(costs)
        total = sum(costs.values())

        dominance_rows.append(
            {
                "asset_class": asset,
                "trade_size": label,
                "trade_size_usd": size,
                "dominant": dominant,
                "total_bps": total,
            }
        )

dominance = pl.DataFrame(dominance_rows)

# %% [markdown]
# <a id="dominance-map-and-crossover-sizes"></a>
#
# ### 主导成本分布图与交叉规模
#
# 单元格颜色表示占比最大的成本组成部分或多个组成部分恰好并列最大；标注给出单边总成本以供参考。这样可以将主导项与成本大小区分开来。

# %%
component_codes = {"Commission": 0, "Spread": 1, "Impact": 2, "Commission + Spread": 3}
dominance = dominance.with_columns(
    component_code=pl.col("dominant").replace_strict(component_codes, return_dtype=pl.Int8)
)
dom_pivot = dominance.pivot(on="trade_size", index="asset_class", values="component_code")
col_order = ["asset_class"] + size_labels
dom_pivot = dom_pivot.select([c for c in col_order if c in dom_pivot.columns])

data = dom_pivot.drop("asset_class").to_numpy()
asset_names = dom_pivot["asset_class"].to_list()
total_lookup = {
    (row["asset_class"], row["trade_size"]): row["total_bps"]
    for row in dominance.iter_rows(named=True)
}

# %% [markdown]
# 图表对三个成本组成部分和并列类别使用共享的 ML4T 调色板。

# %%
fig, ax = plt.subplots()
dominance_cmap = ListedColormap(
    [COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["neutral"]]
)
im = ax.imshow(data, cmap=dominance_cmap, aspect="auto", vmin=-0.5, vmax=3.5)
ax.set_xticks(range(len(size_labels)))
ax.set_xticklabels(size_labels)
ax.set_yticks(range(len(asset_names)))
ax.set_yticklabels(asset_names)
ax.set_xlabel("Trade Size")

for i in range(len(asset_names)):
    for j in range(len(size_labels)):
        total_bps = total_lookup[(asset_names[i], size_labels[j])]
        text_color = "white" if data[i, j] in (0, 2, 3) else COLORS["blue"]
        ax.text(j, i, f"{total_bps:.1f}", ha="center", va="center", color=text_color)

colorbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3])
colorbar.ax.set_yticklabels(["Commission", "Spread", "Impact", "Commission + Spread"])
add_message_title(
    ax,
    "Largest cost component and total one-way cost by market and trade size",
    subtitle="Color shows the largest component or tie; labels show total one-way cost in bps",
    source="Illustrative parameters displayed above; square-root impact model",
)
show_with_alt(
    fig,
    "A grid of markets by trade size, each cell colored by whichever cost component is "
    "largest and labelled with the total one-way cost in basis points. Commission or spread "
    "dominates the small sizes everywhere; impact takes the largest sizes in three of the "
    "markets, and the labelled totals climb fastest along the least liquid row.",
)

# %% [markdown]
# 价格冲击交叉点求解的是模型中价格冲击等于较大固定成本组成部分时的订单规模。若交叉点落在图示范围之外，就能解释为何某些行在整张图中保持同一种颜色。

# %%
crossover_rows = []
for asset, params in cost_params.items():
    fixed_component = max(params["commission_bps"], params["spread_bps"])
    impact_scale = params["impact_eta"] * params["sigma"] * 10_000
    crossover_usd = params["adv_usd"] * (fixed_component / impact_scale) ** 2
    crossover_rows.append(
        {
            "asset_class": asset,
            "largest_fixed_component_bps": fixed_component,
            "impact_crossover_usd": crossover_usd,
        }
    )

crossover_df = pl.DataFrame(crossover_rows).sort("impact_crossover_usd")
crossover_df

# %% tags=["results"]
million_dominance = dominance.filter(pl.col("trade_size_usd") == 1_000_000).sort("asset_class")
million_reading = ", ".join(
    f"{row['asset_class']}: {row['dominant'].lower()}"
    for row in million_dominance.iter_rows(named=True)
)
display(
    Markdown(
        f"**Conditional reading:** At the $1 million scenario size, the largest components are "
        f"{million_reading}. These results follow from the displayed assumptions; they are not "
        "empirical claims about every venue or instrument."
    )
)

# %% [markdown]
# <a id="4-case-study-cost-assumptions"></a>
#
# ## 4. 案例研究中的成本假设
#
# 本书中的每个案例研究都在各自的 `config/setup.yaml` 中记录成本假设，并按市场实际收费的单位填写。下方章节读取全部九个文件，并指出哪些已经给出基点数值（本书其他回测使用的扣减单位），哪些仍需先提供价格、乘数或实际点差才能换算。

# %%
CASE_STUDIES = [
    "etfs",
    "crypto_perps_funding",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "us_firm_characteristics",
    "fx_pairs",
    "cme_futures",
    "sp500_options",
    "us_equities_panel",
]

setup_data = {}
for cs_id in CASE_STUDIES:
    setup_path = get_case_study_source_dir(cs_id) / "config" / "setup.yaml"
    if not setup_path.exists():
        continue
    setup_data[cs_id] = yaml.safe_load(setup_path.read_text())

missing_setups = sorted(set(CASE_STUDIES) - set(setup_data))
if missing_setups:
    raise FileNotFoundError(f"Missing case-study setup files: {missing_setups}")
if len(setup_data) != len(CASE_STUDIES):
    raise ValueError("Case-study setup IDs are not unique")

print(f"Loaded cost configurations: {len(setup_data)}/{len(CASE_STUDIES)}")

# %% [markdown]
# <a id="reading-each-configurations-cost-unit"></a>
#
# ### 读取各配置中的成本单位
#
# 下方函数检查一个 `costs:` 区块，并报告其使用的单位、区块中已有的基点数值，以及缺少基点数值时尚需补充的交易细节。


# %%
def cost_schema_row(cs_id: str, setup: dict) -> dict:
    """描述案例研究的成本结构，不虚构统一单位下的数值。"""
    costs = setup.get("costs", {})
    if "round_trip_cost_bps" in costs:
        classification = (
            "round-trip bps",
            float(costs["round_trip_cost_bps"]),
            "direct configuration value",
        )
    elif "fee_schedule" in costs and "taker_bps" in costs["fee_schedule"]:
        classification = (
            "bps per side",
            float(costs["fee_schedule"]["taker_bps"]),
            "one-way taker scenario",
        )
    elif "per_share" in costs:
        classification = ("USD per share plus spread", None, "needs price and turnover")
    elif "commission_per_contract" in costs:
        classification = ("USD per contract plus ticks", None, "needs contract details")
    elif "spread_bps" in costs:
        classification = ("pair-specific spread range", None, "needs observed spread")
    elif "per_leg_cost_bps_range" in costs:
        classification = ("per-leg bps range", None, "no selected scenario")
    else:
        classification = ("component-specific", None, "needs trade details")

    native_unit, comparable_value, comparison_status = classification
    components = costs.get("components", [])
    component_names = list(components) if isinstance(components, dict) else components
    return {
        "case_study": cs_id,
        "cost_class": costs.get("class", "unspecified"),
        "components": ", ".join(component_names),
        "native_unit": native_unit,
        "configured_bps": comparable_value,
        "comparison_status": comparison_status,
    }


# %%
cost_schema_df = pl.DataFrame([cost_schema_row(cs_id, setup_data[cs_id]) for cs_id in CASE_STUDIES])
cost_schema_df

# %% [markdown]
# **解读：**只有当配置中已经给出基点数值时，`configured_bps` 列才会填写。其他每行都指出缺少什么，且本章后续会有相应 notebook 补足：`02_spread_estimation` 会测量外汇和股票记录所需的点差，`03_market_impact_calibration` 会拟合将订单规模转换为成本的价格冲击系数。

# %% [markdown]
# <a id="5-breakeven-alpha-analysis"></a>
#
# ## 5. 盈亏平衡 Alpha 分析
#
# 盈亏平衡 alpha 是抵消成本所需的毛收益。将年度名义成交额换手率定义为一年内成交金额除以平均组合资本。若单边成本按每美元成交金额计：
#
# $$\alpha_{\text{breakeven}} =
# \text{annual traded-notional turnover}
# \times \frac{\text{one-way cost in bps}}{10{,}000}$$
#
# 这两个输入均取自下方网格，而非从某个策略测得；因此结果表示具有该换手率和成本的策略所面临的收益门槛，并非任何特定策略的估计值。

# %%
annual_turnover_grid = [1, 3, 6, 12, 24, 60]
one_way_cost_grid = [1, 3, 5, 10, 20]
breakeven_rows = [
    {
        "annual_traded_notional": turnover,
        "one_way_cost_bps": cost_bps,
        "breakeven_alpha_pct": breakeven_alpha(turnover, cost_bps) * 100,
    }
    for turnover in annual_turnover_grid
    for cost_bps in one_way_cost_grid
]
breakeven_df = pl.DataFrame(breakeven_rows)
breakeven_df

# %% [markdown]
# <a id="breakeven-sensitivity-map"></a>
#
# ### 盈亏平衡敏感性图
#
# 每个标注值均根据图示的换手率轴和成本轴计算。

# %%
be_pivot = breakeven_df.pivot(
    on="one_way_cost_bps",
    index="annual_traded_notional",
    values="breakeven_alpha_pct",
).sort("annual_traded_notional")
be_data = be_pivot.drop("annual_traded_notional").to_numpy()
turnover_labels = be_pivot["annual_traded_notional"].to_list()
cost_labels = [int(column) for column in be_pivot.columns[1:]]

fig, ax = plt.subplots()
cost_cmap = LinearSegmentedColormap.from_list(
    "ml4t_cost",
    [COLORS["silver_muted"], COLORS["amber"], COLORS["copper"]],
)
im = ax.imshow(be_data, cmap=cost_cmap, aspect="auto")
ax.set_xticks(range(len(cost_labels)), labels=cost_labels)
ax.set_yticks(range(len(turnover_labels)), labels=turnover_labels)
ax.set_xlabel("One-way cost per dollar traded (bps)")
ax.set_ylabel("Annual traded notional / average capital (x)")
for row_idx in range(len(turnover_labels)):
    for col_idx in range(len(cost_labels)):
        ax.text(col_idx, row_idx, f"{be_data[row_idx, col_idx]:.2f}%", ha="center", va="center")

fig.colorbar(im, ax=ax, label="Breakeven annual alpha (%)")
add_message_title(
    ax,
    "Breakeven gross annual alpha by turnover and one-way cost",
    subtitle="Breakeven gross alpha under explicit turnover and cost scenarios",
    source="Scenario grid computed from the breakeven formula above",
)
show_with_alt(
    fig,
    "A grid of annual turnover by one-way cost, each cell labelled with the gross annual return needed to break even. The requirement rises from a fraction of a percent to double digits across the grid.",
)

# %% tags=["results"]
example_turnover = 12
example_cost_bps = 5
example_breakeven = breakeven_df.filter(
    (pl.col("annual_traded_notional") == example_turnover)
    & (pl.col("one_way_cost_bps") == example_cost_bps)
)["breakeven_alpha_pct"].item()
display(
    Markdown(
        f"**Sensitivity reading:** Trading {example_turnover} times average capital per year at "
        f"{example_cost_bps} bps per dollar requires {example_breakeven:.2f}% annual gross alpha "
        "just to cover transaction costs. For your own strategy, read the turnover off its "
        "realized fills and the cost off a model calibrated to the market it trades."
    )
)

# %% [markdown]
# <a id="6-borrow-costs-for-long-short-strategies"></a>
#
# ## 6. 多空策略的借券成本
#
# 卖空股票需要先借入股票；只要头寸仍然持有，出借方就会持续收取借券费用。该费用按借入股票价值的年化费率报价，因此是持续发生的成本，而非每笔交易成本，并且只对组合的空头部分适用。易于借入的大盘股年费率可能只有几十个基点，而难以借到的股票可能达到几个百分点；费率还会随需求变化，因此下方曲线展示的是一个范围，而非估计单一费率。
#
# 每条曲线都固定组合，只改变借券费率。横轴的毛 alpha 是扣除任何成本之前的收益；纵轴表示扣除交易成本和借券成本后剩余的收益。下方设置说明各个固定参数代表什么。

# %%
borrow_rate_scenarios = [40, 100, 200, 500, 1000]
short_allocation = 0.50
annual_traded_notional = 3.6
one_way_trading_cost_bps = 20
trading_cost_drag_bps = annual_traded_notional * one_way_trading_cost_bps
gross_alphas = np.linspace(0, 700, 120)

print(
    f"Short side {short_allocation:.0%} of capital - borrow is charged on this half only\n"
    f"Trades {annual_traded_notional}x capital per year at {one_way_trading_cost_bps} bps "
    f"one way, so trading costs {trading_cost_drag_bps:.0f} bps per year\n"
    f"Borrow rates spanned: {borrow_rate_scenarios} bps per year on the amount borrowed"
)

fig, ax = plt.subplots()
for borrow_bps, color in zip(
    borrow_rate_scenarios,
    ml4t_palette(len(borrow_rate_scenarios), categorical=True),
    strict=True,
):
    net_alpha = gross_alphas - trading_cost_drag_bps - borrow_bps * short_allocation
    ax.plot(gross_alphas, net_alpha, color=color, label=f"Borrow: {borrow_bps} bps/year")

ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
ax.set_xlabel("Gross Alpha (bps/year)")
ax.set_ylabel("Net Alpha (bps/year)")
ax.legend(loc="upper left")
add_message_title(
    ax,
    "Net alpha against gross alpha, one line per borrow rate",
    subtitle="Net of trading-cost drag and of borrow charged on the short half of the book",
    source="Borrow-rate scenarios and portfolio assumptions stated above; not a market sample",
)

show_with_alt(
    fig,
    "Five lines of net alpha against gross alpha, one per borrow rate. All are parallel and shifted down; higher borrow rates cross zero at higher gross alpha.",
)

# %% tags=["results"]
example_gross_alpha_bps = 200
low_borrow_bps = borrow_rate_scenarios[0]
high_borrow_bps = borrow_rate_scenarios[2]
low_borrow_net = example_gross_alpha_bps - trading_cost_drag_bps - low_borrow_bps * short_allocation
high_borrow_net = (
    example_gross_alpha_bps - trading_cost_drag_bps - high_borrow_bps * short_allocation
)
display(
    Markdown(
        f"**Scenario reading:** At {example_gross_alpha_bps} bps gross alpha, the modeled net "
        f"alpha is {low_borrow_net:.0f} bps with a {low_borrow_bps} bps borrow rate and "
        f"{high_borrow_net:.0f} bps with a {high_borrow_bps} bps rate. Borrow is charged per "
        "security and per day, so a portfolio-level rate like these is a placeholder until the "
        "actual borrow quotes for the names being shorted are in hand."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **换算费率前，先弄清其计费基数。** 按股收费只有结合股价后才能转化为名义金额比例；按合约收费则需要价格和合约乘数。应明确记录交易细节，而不是假定一个典型值，因为整个成本估算都建立在这一假设上。
#
# 2. **只有当成交量和价格描述同一笔交易时，才能将两者相乘。** 成交股数乘以实际成交收盘价，得到的是成交金额；成交股数乘以拆股和分红复权后的收盘价，则不是。若成交量统计的是价格更新次数而非交易量，就完全无法换算为美元金额。在把成交额当作数值使用前，应先确认手头价格序列的实际含义。
#
# 3. **应针对计划交易的规模判断哪项成本占主导，而非泛泛而谈。** 佣金和点差按每美元金额固定；价格冲击会随订单规模增大，因此主导项会在某个规模处发生变化。求出价格冲击超过较大的固定成本项时的订单规模，再判断自己的订单位于其哪一侧。
#
# 4. **将单笔成本乘以换手率，得到年度收益门槛。** 资本一年内周转数次，会把单笔看似很小的成本累积成策略必须先赚取、才能开始盈利的收益要求。
#
# 5. **借券成本应与交易成本分开计入。** 它随持有时间累计，且只对空头部分收取，因此不随换手率缩放，也不能并入单笔交易成本。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 六个面板覆盖的日期并不相同，因此成交金额比较混合了不同观测窗口；某个市场看起来更活跃，也可能只是因为它的观测期恰好更繁忙。
# - 费率表记录的是某一日期公布的费率。费率表会变化，账户所处等级也会影响实际收费。
# - 第3、5、6节的场景参数均为整数近似值，并非根据这些数据集拟合得到的估计。它们确定答案的变化形态，而非其具体量级。
# - 价格冲击模型假设订单以恒定速度在大约一天内完成。若执行速度更快，实际成本会高于平方根定律的估计；`05_almgren_chriss_optimal_execution` 会具体说明这一点。
#
# **下一步**：`02_spread_estimation` 根据日线估计点差，`03_market_impact_calibration` 拟合上文使用的价格冲击系数。
#
# **书中对应内容**：第18章第18.1节和第18.2节。
