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
# <a id="cme-futures--exploratory-data-analysis"></a>
#
# # CME 期货探索性数据分析
#
# **Docker 镜像**：`ml4t`
#
# **研究目的**：分析包含 30 个品种的 CME 期货数据集（Databento，小时频，2011—2025 年），
# 说明后续 notebook 依赖的单合约与连续合约结构。
#
# **学习目标**：
#
# - 理解期货数据层级：品种 → 单合约 → 连续合约序列。
# - 使用 `load_cme_futures` 读取单合约与连续换月序列，并检查标准的
#   `timestamp` / `product` 字段模式。
# - 汇总各品种的数据覆盖期，并按资产类别分组。
# - 在代表性连续合约序列上检验 OHLC 不变量。
#
# **书中对应内容**：§2.2，“The asset-class market data landscape”中的期货部分。
#
# **前置条件**：`data` 包已加入 `PYTHONPATH`；CME Parquet 数据已存放在
# `ML4T_DATA_PATH/futures/`。若数据缺失，执行 `python data/futures/market/download.py`，
# 该命令需要 Databento API key。

# %%
"""CME 期货：期货品种池的探索性数据分析。"""

import plotly.graph_objects as go
import polars as pl

from data import list_cme_products, load_cme_futures
from utils.data_quality import check_ohlc_invariants
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值
MAX_SYMBOLS = 0  # 0 表示全部品种

# %% [markdown]
# <a id="1-configuration-and-data-discovery"></a>
#
# ## 1. 配置与数据发现
#
# 期货数据采用 Hive 分区结构，以提高查询效率：
# - `futures/continuous/product={PRODUCT}/`：按成交量换月的小时频连续合约；
# - `futures/individual/{PRODUCT}/data.parquet`：单合约价格数据。
#
# 使用 `load_cme_futures()` 读取数据，以利用分区裁剪。

# %%
# 通过 CME loader 获取可用品种
products = list_cme_products()

print("=== Futures Universe ===")
print(f"Available products: {len(products)}")
print(f"\nProducts: {', '.join(products)}")

# %% [markdown]
# 将每个品种映射到较粗的资产类别。该映射覆盖数据集中的全部品种；后续章节在构建交易池
# 和编制风险报告时使用相同类别标签。

# %%
ASSET_CLASS_MAP = {
    "ES": "Equity Index",
    "NQ": "Equity Index",
    "YM": "Equity Index",
    "RTY": "Equity Index",
    "ZN": "Rates",
    "ZB": "Rates",
    "ZF": "Rates",
    "ZT": "Rates",
    "CL": "Energy",
    "NG": "Energy",
    "HO": "Energy",
    "RB": "Energy",
    "GC": "Metals",
    "SI": "Metals",
    "HG": "Metals",
    "PL": "Metals",
    "6E": "FX",
    "6J": "FX",
    "6B": "FX",
    "6A": "FX",
    "6C": "FX",
    "6S": "FX",
    "ZC": "Grains",
    "ZS": "Grains",
    "ZW": "Grains",
    "ZM": "Grains",
    "ZL": "Grains",
    "LE": "Livestock",
    "HE": "Livestock",
    "GF": "Livestock",
}

# 每个资产类别使用一种符合品牌风格的颜色，下方所有图表都会重复使用，使各类别在整个 Notebook 中保持相同颜色。
ASSET_CLASS_COLORS = {
    "Equity Index": COLORS["blue"],
    "Rates": COLORS["amber"],
    "Energy": COLORS["copper"],
    "Metals": COLORS["slate"],
    "FX": COLORS["neutral"],
    "Grains": COLORS["positive"],
    "Livestock": COLORS["blue_light"],
}

# %%
unmapped = [p for p in products if p not in ASSET_CLASS_MAP]
if unmapped:
    raise ValueError(
        f"{unmapped} have no asset class. The map above is written by hand and the product "
        "list comes from the data, so a newly captured product has to be added here."
    )

# %%
class_counts = (
    pl.DataFrame({"product": products})
    .with_columns(asset_class=pl.col("product").replace(ASSET_CLASS_MAP))
    .group_by("asset_class")
    .len()
    .sort(["len", "asset_class"], descending=[True, False])
)

fig = go.Figure(
    go.Bar(
        x=class_counts["asset_class"].to_list(),
        y=class_counts["len"].to_list(),
        marker_color=[ASSET_CLASS_COLORS[c] for c in class_counts["asset_class"].to_list()],
        text=class_counts["len"].to_list(),
        textposition="outside",
    )
)
fig.update_layout(
    title="Products per asset class",
    xaxis_title="Asset class",
    yaxis_title="Number of products",
    height=420,
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "A bar chart counting products in each asset-class bucket, sorted from largest to "
    "smallest, with the count written above each bar. No bucket holds more than about a "
    "fifth of the universe.",
)

# %% [markdown]
# 资产池分布在多个资产类别中，而非集中于单一类别，因此适合用于后续跨资产研究。不过各类别并不均衡，后续分析
# 应继续使用上方的数量，而不要假定分布均匀。

# %% [markdown]
# <a id="2-data-structure-example-e-mini-sp-500-es"></a>
#
# ## 2. 数据结构示例：E-mini S&P 500（ES）
#
# <a id="futures-key-hierarchy"></a>
#
# ### 期货数据层级
#
# | 层级 | 示例 | 含义 |
# |-------|---------|-------------|
# | **品种** | ES | 标的品种，即 E-mini S&P 500 |
# | **单合约** | ESH4 | 特定到期月份，即 2024 年 3 月 |
# | **连续合约** | c0, c1 | 近月、次近月 |

# %%
es_individual = load_cme_futures(products=["ES"], continuous=False, frequency="hourly")

print("=== ES Individual Contracts ===")
print(f"Shape: {es_individual.shape}")
print(f"Columns: {es_individual.columns}")
print(f"Date range: {es_individual['timestamp'].min()} to {es_individual['timestamp'].max()}")
print(f"Unique contracts: {es_individual['instrument_id'].n_unique()}")

# %%
es_continuous = load_cme_futures(products=["ES"], tenors=[0], continuous=True, frequency="hourly")

print("=== ES Continuous Series (front month) ===")
print(f"Shape: {es_continuous.shape}")
print(f"Date range: {es_continuous['timestamp'].min()} to {es_continuous['timestamp'].max()}")

# %% [markdown]
# 近月连续合约序列将连续到期的单个合约拼接成一段价格历史。以日频绘制时，曲线看起来没有中断，这正是换月从
# 外观上应有的样子；`06_futures_continuous` 会展开说明拼接会如何影响换月前后的收益。

# %%
es_daily = (
    es_continuous.sort("timestamp")
    .group_by(pl.col("timestamp").dt.date().alias("date"), maintain_order=True)
    .agg(pl.col("close").last())
)

fig = go.Figure(
    go.Scatter(
        x=es_daily["date"].to_list(),
        y=es_daily["close"].to_list(),
        mode="lines",
        line=dict(color=COLORS["blue"], width=1),
        name="ES front month",
    )
)
fig.update_layout(
    title="ES front-month close, spliced at the volume roll",
    xaxis_title="Date",
    yaxis_title="Price",
    height=420,
)
show_plotly_with_alt(
    fig,
    "A daily closing price line for the E-mini S&P 500 front-month continuous series. It "
    "runs unbroken across the whole window, rising overall with the drawdowns of 2020 and "
    "2022 visible, and shows no step or gap where one contract hands over to the next.",
)

# %% [markdown]
# 拼接处看不出断点，这既是其目的，也是风险所在：无论换月处理是否正确，序列看起来都连续，因此这张图无法证明
# 处理正确。`06_futures_continuous` 会根据单个合约构建相同的序列，并与供应商提供的序列比较；这是这张图无法
# 完成的检验。

# %% [markdown]
# 每个单独合约只在到期前的一段有限时间内交易。按 `instrument_id` 聚合即可观察换月模式——季度合约会在换月
# 期间重叠交易。

# %%
contract_stats = (
    es_individual.group_by("instrument_id")
    .agg(
        pl.col("timestamp").min().alias("first_trade"),
        pl.col("timestamp").max().alias("last_trade"),
        pl.col("volume").sum().alias("total_volume"),
        pl.len().alias("observations"),
    )
    .sort("first_trade")
)
print(f"Total ES contracts: {len(contract_stats)}")

# %% [markdown]
# 下图用一条水平条表示最近各合约的交易窗口。当相邻两条横线重叠时，临近到期的合约和下一份合约会同时报价；
# 这段重叠时间就是换月期，连续合约需要在其中选择换月日期。

# %%
RECENT_CONTRACTS = 24
recent = contract_stats.tail(RECENT_CONTRACTS)

fig = go.Figure()
for row in recent.iter_rows(named=True):
    fig.add_trace(
        go.Scatter(
            x=[row["first_trade"], row["last_trade"]],
            y=[str(row["instrument_id"]), str(row["instrument_id"])],
            mode="lines",
            line=dict(color=COLORS["copper"], width=6),
            showlegend=False,
        )
    )
fig.update_layout(
    title="Trading window of each ES contract",
    xaxis_title="Date",
    yaxis_title="Contract (instrument_id)",
    yaxis=dict(type="category"),
    height=560,
)
show_plotly_with_alt(
    fig,
    "One horizontal bar per contract, stacked in order of first trade. Each bar spans "
    "several months and starts before the bar below it ends, so consecutive contracts are "
    "quoted at the same time for part of their lives.",
)

# %% [markdown]
# 每份合约会交易数月，相邻合约则会在换月前后重叠一段时间。正是这种重叠使按成交量换月成为可能：在这几周内，
# 两份合约都有流动性，而哪份合约是近月合约会逐日变化。

# %% [markdown]
# <a id="3-coverage-summary"></a>
#
# ## 3. 数据覆盖概览
#
# 检查全部品种的数据可用性。


# %% [markdown]
# 读取每个品种的近月连续合约（`tenor=0`），记录行数与日期范围，以汇总各品种覆盖情况。


# %%
def get_product_coverage(product_list: list[str]) -> pl.DataFrame:
    """汇总各品种近月连续合约的数据覆盖情况。"""
    summaries = []
    for product in product_list:
        df = load_cme_futures(products=[product], tenors=[0], continuous=True, frequency="hourly")
        summaries.append(
            {
                "product": product,
                "asset_class": ASSET_CLASS_MAP[product],
                "rows": len(df),
                "start_date": str(df["timestamp"].min())[:10],
                "end_date": str(df["timestamp"].max())[:10],
            }
        )
    return pl.DataFrame(summaries)


# %%
coverage = get_product_coverage(products)
print(f"Loaded {len(coverage)} continuous series, {coverage['rows'].sum():,} hourly bars total")
print(
    f"Earliest history starts {coverage['start_date'].min()}; latest starts {coverage['start_date'].max()}"
)

# %% [markdown]
# 每个品种用一条水平条表示其近月连续合约的历史跨度，并按资产类别分组着色。某条水平条起始较晚，意味着
# Databento 较晚才开始采集该品种的数据，而不是该品种当时才开始交易——这一差别很重要，因为回测从面板中读到的
# 是后者，却可能将其误认为前者。

# %%
cov_timeline = coverage.with_columns(
    pl.col("start_date").str.to_date(),
    pl.col("end_date").str.to_date(),
).sort(["asset_class", "start_date"])

fig = go.Figure()
seen: set[str] = set()
for row in cov_timeline.iter_rows(named=True):
    cls = row["asset_class"]
    fig.add_trace(
        go.Scatter(
            x=[row["start_date"], row["end_date"]],
            y=[row["product"], row["product"]],
            mode="lines",
            line=dict(color=ASSET_CLASS_COLORS[cls], width=7),
            name=cls,
            legendgroup=cls,
            showlegend=cls not in seen,
        )
    )
    seen.add(cls)
fig.update_layout(
    title="First and last session per product",
    xaxis_title="Date",
    yaxis_title="Product",
    height=760,
    legend_title="Asset class",
)
show_plotly_with_alt(
    fig,
    "One horizontal bar per product spanning its continuous history, grouped and coloured "
    "by asset class. Most bars start at the left edge and run to the right edge; a small "
    "number begin several years in, and none stops early.",
)

# %% [markdown]
# 大多数品种覆盖了完整时间窗口，少数品种在中途才加入。因此，如果要求每个日期都有所有品种数据，构建出的面板
# 会比数据实际允许的范围更短。选择共同样本区间前，应先核对上方各品种的起始日期。

# %% [markdown]
# <a id="4-data-quality"></a>
#
# ## 4. 数据质量

# %%
invariants = check_ohlc_invariants(es_continuous)
print("=== OHLC Invariants (ES Continuous) ===")
for row in invariants.iter_rows(named=True):
    status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
    print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **期货品种不等于一条序列。** 品种、单合约和连续合约序列是三个不同概念。每份合约都有自身的观测价格历史，
#   并在到期时结束；连续序列则通过连接连续合约形成一段长历史，而没有任何单一合约曾经完整交易过这段历史。
#   后续流程都读取近月连续合约；若要确定某个价格来自哪份合约，则应查看 `instrument_id`。
# - **连续序列是构造出来的，构造方式需要选择。** 此处的无断点曲线是按成交量换月后拼接的结果。对同一组单合约
#   使用不同的换月规则，会得到不同历史，因此下一份 Notebook 会明确选择调整方法；它并非数据本身固有的属性。
# - **合约窗口会重叠，换月发生在重叠区间内。** 两份合约同时报价并非重复数据，而是换月规则需要在其中选择日期的
#   时段；该窗口的宽度也会影响这一选择的后果。
# - **历史开始较晚通常表示采集开始日期，而非上市日期。** 面板中看不出两者的区别，但回测会受到决定性影响，
#   因此覆盖范围图绘制了每个品种的历史，而不是只报告一个起始日期。
# - **分类是手工编写的，因此要对照数据进行检查。** 资产类别映射来自本仓库，而非交易所；如果加载器返回映射中
#   未定义的品种，Notebook 会中止并显示清晰的错误信息。
#
# **已知局限。** OHLC 不变量只在一个品种的连续序列上检查，并未覆盖整个资产池；本章也没有 Notebook 对 CME
# 面板整体执行这类检查。`13_data_quality_framework` 会在美国股票数据上展示验证方法，因此方法可以迁移，但覆盖
# 范围不会自动扩展到 CME。此处的连续序列未经过复权，因此跨换月计算的收益会包含两份合约之间的价格差，而不只是
# 市场变动。此外，小时 Bar 使用 UTC 时间戳，这并非这些品种实际交易时段所采用的时间网格；
# `05_futures_session_aggregation` 会将它们按交易时段进行聚合。
#
# **下一步**：`05_futures_session_aggregation` 会将小时 Bar 对齐到 CME 交易时段；
# `06_futures_continuous` 会介绍换月检测，以及比率、差值和日历调整方法。第 8 章会在此基础上构建期限结构和
# 换月收益特征。
