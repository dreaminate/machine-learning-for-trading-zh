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
# **对应章节**：§2.2“各资产类别的市场数据版图”中的期货部分。
#
# **前置条件**：`data` 包已加入 `PYTHONPATH`；CME Parquet 数据已存放在
# `ML4T_DATA_PATH/futures/`。若数据缺失，执行 `python data/futures/market/download.py`，
# 该命令需要 Databento API key。

# %%
"""CME 期货：期货品种池的探索性数据分析。"""

import polars as pl

from data import list_cme_products, load_cme_futures
from utils.data_quality import check_ohlc_invariants

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值
MAX_SYMBOLS = 0  # 0 表示全部品种

# %% [markdown]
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

# %%
# 按资产类别统计品种数量
class_counts = (
    pl.DataFrame({"product": products})
    .with_columns(asset_class=pl.col("product").replace(ASSET_CLASS_MAP))
    .group_by("asset_class")
    .len()
    .sort(["len", "asset_class"], descending=[True, False])
)

print("Products by Asset Class:")
class_counts

# %% [markdown]
# ## 2. 数据结构示例：E-mini S&P 500（ES）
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
# 每个单合约只在到期前的有限时间内交易。按 `instrument_id` 汇总可以观察换月规律：
# 季度合约在移仓期间会有一段重叠交易期。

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
print("Most recent 5 contracts:")
contract_stats.tail(5)

# %% [markdown]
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
print(f"Products with data: {len(coverage)} / {len(products)}")
print("Coverage by asset class:")
coverage.group_by("asset_class").len().sort(["len", "asset_class"], descending=[True, False])

# %% [markdown]
# 从各资产类别中选择若干代表性品种：

# %%
key_products = ["ES", "NQ", "CL", "GC", "ZN", "6E", "ZC"]
coverage.filter(pl.col("product").is_in(key_products))

# %% [markdown]
# ## 4. 数据质量

# %%
invariants = check_ohlc_invariants(es_continuous)
print("=== OHLC Invariants (ES Continuous) ===")
for row in invariants.iter_rows(named=True):
    status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
    print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%")

# %% [markdown]
# ## 要点
#
# 1. **30 个品种，覆盖 7 类资产**：外汇 6 个、谷物 5 个，能源、股票指数、金属和利率
#    各 4 个，畜牧产品 3 个。
# 2. **数据层级**：每个品种包含 100 多个单合约，ES 为 194 个，并有一条或多条连续合约序列。
#    除非明确需要合约级数据，后续 notebook 默认使用近月连续合约。
# 3. **小时频数据**：历史最长的品种完整覆盖 2011-01-02 至 2025-12-30。ES 单合约数据
#    从 2016 年开始，因为更早的合约已经到期退出。
# 4. **标准 schema**：时间字段为 `timestamp`，实体字段为 `product`。CME 合约身份较复杂，
#    单合约还需结合 `instrument_id`。
# 5. **ES 连续合约的 OHLC 不变量成立率为 100%**：六项检查在所有观测上均通过。
#
# ### 后续内容
#
# - **`05_futures_session_aggregation`**：将小时 bar 对齐到 CME 交易时段。
# - **`06_futures_continuous`**：识别换月，并比较比例、价差和日历三种调整方法。
# - **第 8 章**：基于期限结构和展期收益进行特征工程。
