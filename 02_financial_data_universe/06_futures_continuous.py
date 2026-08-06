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
# # 构造期货连续合约
#
# **Docker 镜像**：`ml4t`
#
# **研究目的**：从逐个到期的单合约构造期货连续价格序列，包括识别换月、比较原始价格、
# Panama 加法后复权和比例乘法后复权，并与供应商构造的连续合约序列进行对照。
#
# **学习目标**：
#
# - 根据成交量识别近月合约和换月日期，并使用禁止回切约束避免虚假切换。
# - 应用 Panama 加法后复权，保持换月前后以美元计量的 P&L 连续。
# - 应用比例乘法后复权，保持换月前后百分比收益率连续。
# - 将自建连续价格与 Databento 预构建序列对照，并量化差异。
#
# **对应章节**：§2.2“各资产类别的市场数据版图”中的期货部分。这里的方法比较解释了
# §2.2 中的工程选择：同时保存单合约原始历史和一种或多种连续合约版本。
#
# **前置条件**：`data` 包已加入 `PYTHONPATH`；ES 单合约 Parquet 数据位于
# `ML4T_DATA_PATH/futures/market/individual/ES/data.parquet`，合约定义文件位于
# `ML4T_DATA_PATH/futures/market/contract_definitions.parquet`。

# %%
"""构造期货连续合约。"""

import re
from datetime import UTC, date, datetime

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_cme_futures
from utils import ML4T_DATA_PATH

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值

# %% [markdown]
# ## 1. 理解数据结构
#
# ### 1.1 读取单合约数据

# %%
es_individual = load_cme_futures(products=["ES"], frequency="hourly", continuous=False)

print(f"Individual contracts: {es_individual.shape}")
print(f"Unique contracts (by instrument_id): {es_individual['instrument_id'].n_unique()}")
print(f"Date range: {es_individual['timestamp'].min()} to {es_individual['timestamp'].max()}")
print("Sample:")
es_individual.head()

# %%
contract_stats = (
    es_individual.group_by("instrument_id")
    .agg(
        pl.col("timestamp").min().alias("first_trade"),
        pl.col("timestamp").max().alias("last_trade"),
        pl.col("volume").sum().alias("total_volume"),
        pl.len().alias("trading_days"),
    )
    .sort("first_trade")
)

print(f"Contracts: {len(contract_stats)} (sorted by first trade)")
contract_stats.head(10)

# %% [markdown]
# ### 1.2 合约代码规则
#
# ES 合约代码采用“ES + 月份代码 + 年份”的格式。
#
# 月份代码：
# - H = 3 月，M = 6 月，U = 9 月，Z = 12 月，为标准季度合约；
# - F = 1 月，G = 2 月，J = 4 月，K = 5 月，N = 7 月，Q = 8 月，V = 10 月，X = 11 月。

# %%
_MONTH_CODES = {
    "F": 1,
    "G": 2,
    "H": 3,
    "J": 4,
    "K": 5,
    "M": 6,
    "N": 7,
    "Q": 8,
    "U": 9,
    "V": 10,
    "X": 11,
    "Z": 12,
}
_SYMBOL_RE = re.compile(r"^([A-Z]+)([FGHJKMNQUVXZ])(\d+)$")


def parse_contract_symbol(symbol: str) -> dict:
    """将 ESH24 或 RTYM25 一类期货代码解析为品种、月份和年份。"""
    match = _SYMBOL_RE.match(symbol)
    if not match:
        raise ValueError(f"Cannot parse symbol: {symbol}")
    product, month_code, year_str = match.groups()
    year = int(year_str)
    year = year + 2000 if year < 50 else year + 1900
    return {
        "product": product,
        "month_code": month_code,
        "month": _MONTH_CODES[month_code],
        "year": year,
    }


# %%
defn_path = ML4T_DATA_PATH / "futures" / "market" / "contract_definitions.parquet"
contract_defs = pl.read_parquet(defn_path).filter(pl.col("product") == "ES")
contract_df = (
    pl.DataFrame(
        [
            {**parse_contract_symbol(r["symbol"]), "symbol": r["symbol"]}
            for r in contract_defs.iter_rows(named=True)
        ]
    )
    .join(contract_defs.select("symbol", "expiration"), on="symbol")
    .sort("year", "month")
)
print(f"ES contract definitions: {contract_df.height} contracts")
contract_df.select("symbol", "month_code", "month", "year", "expiration").head(10)

# %% [markdown]
# ### 1.3 根据合约代码推断到期日
#
# 在没有单独合约定义文件时，可以根据合约代码推断到期信息。例如，ES 合约中的 ESH24
# 表示 2024 年 3 月，ESM24 表示 2024 年 6 月。

# %% [markdown]
# `parse_contract_symbol` 与合约定义 Parquet 可以给出实际到期日。若某个品种只有代码、
# 没有定义文件，可暂用合约月份的 15 日近似到期日。该近似足以识别换月，但不能用于
# 实物交割安排。

# %%
es_definition = contract_df.select(
    "symbol",
    "year",
    "month",
    pl.struct("year", "month")
    .map_elements(lambda x: date(x["year"], x["month"], 15), return_dtype=pl.Date)
    .alias("expiration"),
)
print(f"ES definition rows: {es_definition.height}")
es_definition.head(10)

# %% [markdown]
# ## 2. 换月识别
#
# “换月”是指从近月合约切换到下一合约。常用方法包括：
#
# 1. **基于成交量**：次月合约日成交量超过近月时换月；
# 2. **基于持仓量**：次月合约持仓量超过近月时换月；
# 3. **固定日程**：到期前 N 天换月，例如到期月第一个星期四。
#
# 本例实现基于成交量的换月方法。


# %%
def identify_front_month(
    individual_df: pl.DataFrame, min_outright_price: float = 500.0
) -> pl.DataFrame:
    """根据成交量识别近月合约，并使用禁止回切约束。"""
    # 只保留单边合约，排除价格约为 50 至 100 美元的跨期价差合约
    outrights = individual_df.filter(pl.col("close") >= min_outright_price)

    # 按合约聚合日成交量
    daily_volume = (
        outrights.with_columns(pl.col("timestamp").dt.date().alias("date"))
        .group_by(["date", "instrument_id"])
        .agg(pl.col("volume").sum().alias("daily_volume"))
    )

    daily_leader = (
        daily_volume.group_by("date")
        .agg(pl.col("instrument_id").sort_by("daily_volume").last().alias("leader"))
        .sort("date")
    )

    # 禁止回切：一旦切换到新的成交量领先合约，就不再切回旧合约
    leader_ids = daily_leader["leader"].to_list()
    dates = daily_leader["date"].to_list()
    used_contracts = {leader_ids[0]}
    current_front = leader_ids[0]
    front = [current_front]

    for i in range(1, len(leader_ids)):
        if leader_ids[i] != current_front and leader_ids[i] not in used_contracts:
            current_front = leader_ids[i]
            used_contracts.add(current_front)
        front.append(current_front)

    daily_front = pl.DataFrame({"date": dates, "front_symbol": front})

    # 将日频近月标识扩展回小时 bar
    hourly = individual_df.select("timestamp").unique().sort("timestamp")
    hourly = hourly.with_columns(pl.col("timestamp").dt.date().alias("date"))
    front_month = hourly.join(daily_front, on="date", how="left").drop("date")

    front_month = front_month.with_columns(
        pl.col("front_symbol").shift(1).alias("prev_front"),
    ).with_columns(
        (pl.col("front_symbol") != pl.col("prev_front")).alias("is_roll"),
    )
    return front_month


# %%
front_months = identify_front_month(es_individual)
print("Front month identification (2024 sample):")
front_months.filter(pl.col("timestamp") >= datetime(2024, 1, 1, tzinfo=UTC)).head(20)

# %%
roll_dates = front_months.filter(pl.col("is_roll"))
print(f"Total roll events: {len(roll_dates)}")
print("Most recent 10 roll dates:")
roll_dates.tail(10).select("timestamp", "prev_front", "front_symbol")

# %% [markdown]
# ### 2.2 基于日历的换月方法
#
# **日历换月**是成交量方法的替代方案：在合约到期前固定天数换月。该方法更简单、时点
# 更可预测，但未必像成交量方法一样准确跟踪流动性迁移。
#
# 常见日历换月规则：
# - 到期前 5 个工作日，较为保守；
# - 首次通知日，适用于实物交割商品；
# - 到期前 2 周，常用于股票指数期货。


# %%
def identify_front_month_calendar(
    individual_df: pl.DataFrame,
    definition_df: pl.DataFrame,
    roll_days_before: int = 5,
) -> pl.DataFrame:
    """按到期前固定天数的日历规则识别近月合约。"""
    # 从合约定义中读取到期日
    # 注意：单合约数据必须包含记录合约代码的 `symbol` 列
    expirations = definition_df.select(["symbol", "expiration"]).with_columns(
        pl.col("expiration").cast(pl.Date).alias("expiry_date")
    )

    # 与单合约数据合并；输入必须有 `symbol` 列
    with_expiry = individual_df.join(expirations, on="symbol", how="left").with_columns(
        pl.col("timestamp").cast(pl.Date).alias("trade_date")
    )

    # 计算距离到期日的天数
    with_expiry = with_expiry.with_columns(
        (pl.col("expiry_date") - pl.col("trade_date")).dt.total_days().alias("days_to_expiry")
    )

    # 只保留距离到期超过 `roll_days_before` 的合约，再为每天选择其中最近到期的合约
    front_month = (
        with_expiry.filter(pl.col("days_to_expiry") > roll_days_before)
        .sort(["timestamp", "days_to_expiry"])
        .group_by("timestamp")
        .first()
        .select(["timestamp", pl.col("symbol").alias("front_symbol")])
        .sort("timestamp")
    )

    # 添加换月标识
    front_month = front_month.with_columns(
        pl.col("front_symbol").shift(1).alias("prev_front"),
    ).with_columns(
        (pl.col("front_symbol") != pl.col("prev_front")).alias("is_roll"),
    )

    return front_month


# %% [markdown]
# 日历换月要求单合约数据包含 `symbol` 列，以便与合约定义表关联。Databento 单合约
# Parquet 使用数值型 `instrument_id`，而不是 ESH24 形式的代码。因此，上述日历逻辑只作
# 教学参考，本 notebook 后续仍使用成交量方法。

# %%
volume_rolls = front_months.filter(pl.col("is_roll"))
print(f"Volume-based rolls (ES, 2016-2025): {len(volume_rolls)}")

# %% [markdown]
# **成交量方法与日历方法的权衡**：
# - **基于成交量**：自然跟随流动性迁移，但换月日期不固定；
# - **基于日历**：换月时点可预测、容易自动化，但可能过早切入流动性较差的合约。
#
# 本 notebook 主要采用**基于成交量**的换月识别，因为它更贴近实际市场中的流动性迁移。

# %% [markdown]
# ## 3. 连续合约复权方法
#
# 从合约 A 换到合约 B 时通常存在价差。若不复权，时间序列会出现人为跳变。
#
# ### 3.1 不复权：原始价格
#
# 直接拼接原始价格；换月日计算出的收益率无效。


# %%
def create_continuous_raw(individual_df: pl.DataFrame, front_months: pl.DataFrame) -> pl.DataFrame:
    """使用未复权原始价格构造连续合约序列。"""
    # 将单合约价格与近月合约标识合并
    continuous = (
        individual_df.join(
            front_months.select(["timestamp", "front_symbol"]), on="timestamp", how="inner"
        )
        .filter(pl.col("instrument_id") == pl.col("front_symbol"))
        .select(["timestamp", "open", "high", "low", "close", "volume", "instrument_id"])
        .sort("timestamp")
    )

    return continuous


# %%
es_continuous_raw = create_continuous_raw(es_individual, front_months)
print(f"Raw continuous series: {len(es_continuous_raw)} hourly bars")
es_continuous_raw.head(10)

# %% [markdown]
# ### 3.2 Panama 加法后复权
#
# 将换月价差加到全部历史价格上。这能保持美元 P&L 连续，但会扭曲较早数据的百分比收益率。
#
# Gap = 新合约收盘价 - 旧合约收盘价
# 复权价格 = 原始价格 + 累计价差
#
# 注意：这里使用加法而不是减法，是为了把历史价格抬升到当前合约的价位，消除换月断点。


# %%
def _compute_roll_gaps(individual_df: pl.DataFrame, front_months: pl.DataFrame) -> pl.DataFrame:
    """计算各换月日的新旧合约收盘价差。"""
    roll_info = front_months.filter(pl.col("is_roll"))
    prices_lookup = individual_df.select(["timestamp", "instrument_id", "close"])

    old_prices = (
        roll_info.select(["timestamp", pl.col("prev_front").alias("instrument_id")])
        .join(prices_lookup, on=["timestamp", "instrument_id"], how="left")
        .rename({"close": "old_close"})
    )

    new_prices = (
        roll_info.select(["timestamp", pl.col("front_symbol").alias("instrument_id")])
        .join(prices_lookup, on=["timestamp", "instrument_id"], how="left")
        .rename({"close": "new_close"})
    )

    return (
        old_prices.select(["timestamp", "old_close"])
        .join(new_prices.select(["timestamp", "new_close"]), on="timestamp", how="inner")
        .with_columns((pl.col("new_close") - pl.col("old_close")).alias("gap"))
        .select(["timestamp", "gap"])
        .drop_nulls()
    )


# %% [markdown]
# ### 应用 Panama 复权
#
# 从当前向历史方向累计应用已计算的价差。


# %%
def create_continuous_panama(
    individual_df: pl.DataFrame, front_months: pl.DataFrame
) -> pl.DataFrame:
    """使用 Panama 加法后复权构造连续合约序列。

    使用 Polars 向量化 join 代替逐行迭代，时间复杂度为 O(n)。
    """
    raw = create_continuous_raw(individual_df, front_months)
    roll_info = front_months.filter(pl.col("is_roll"))

    if len(roll_info) == 0:
        return raw.with_columns(pl.lit(0.0).alias("cumulative_adjustment"))

    gaps_df = _compute_roll_gaps(individual_df, front_months)

    if len(gaps_df) == 0:
        return raw.with_columns(pl.lit(0.0).alias("cumulative_adjustment"))

    # 复权只应用于每个换月日之前的日期，不包含换月日
    raw_with_gaps = raw.join(gaps_df, on="timestamp", how="left").with_columns(
        pl.col("gap").fill_null(0.0)
    )

    # 反向累计求和，并位移一期以排除换月日
    raw_with_gaps = raw_with_gaps.with_columns(
        pl.col("gap")
        .reverse()
        .cum_sum()
        .shift(1)
        .fill_null(0.0)
        .reverse()
        .alias("cumulative_adjustment")
    )

    adjusted = raw_with_gaps.with_columns(
        [
            (pl.col("open") + pl.col("cumulative_adjustment")).alias("adj_open"),
            (pl.col("high") + pl.col("cumulative_adjustment")).alias("adj_high"),
            (pl.col("low") + pl.col("cumulative_adjustment")).alias("adj_low"),
            (pl.col("close") + pl.col("cumulative_adjustment")).alias("adj_close"),
        ]
    )

    return adjusted


# %%
es_continuous_panama = create_continuous_panama(es_individual, front_months)
panama_first = es_continuous_panama["cumulative_adjustment"][0]
print(
    f"Panama-adjusted: cumulative_adjustment at the start of the series = {panama_first:+.2f} "
    f"(adjusts every historical price up by this amount so the most recent contract is unchanged)"
)
es_continuous_panama.select(
    "timestamp", "close", "adj_close", "cumulative_adjustment", "instrument_id"
).head(10)

# %% [markdown]
# ### 3.3 比例乘法复权
#
# 将历史价格乘以新旧合约价格比。这能保持百分比收益率，但会改变以美元计量的金额。
#
# Ratio = 新合约收盘价 / 旧合约收盘价
# 复权价格 = 原始价格 × 累计比例


# %%
def _compute_roll_ratios(individual_df: pl.DataFrame, front_months: pl.DataFrame) -> pl.DataFrame:
    """计算各换月日的新旧合约价格比。"""
    roll_info = front_months.filter(pl.col("is_roll"))
    prices_lookup = individual_df.select(["timestamp", "instrument_id", "close"])

    old_prices = (
        roll_info.select(["timestamp", pl.col("prev_front").alias("instrument_id")])
        .join(prices_lookup, on=["timestamp", "instrument_id"], how="left")
        .rename({"close": "old_close"})
    )

    new_prices = (
        roll_info.select(["timestamp", pl.col("front_symbol").alias("instrument_id")])
        .join(prices_lookup, on=["timestamp", "instrument_id"], how="left")
        .rename({"close": "new_close"})
    )

    return (
        old_prices.select(["timestamp", "old_close"])
        .join(new_prices.select(["timestamp", "new_close"]), on="timestamp", how="inner")
        .filter(pl.col("old_close") != 0)
        .with_columns((pl.col("new_close") / pl.col("old_close")).alias("ratio"))
        .select(["timestamp", "ratio"])
        .drop_nulls()
    )


# %% [markdown]
# ### 应用比例复权
#
# 从当前向历史方向累计应用已计算的价格比。


# %%
def create_continuous_ratio(
    individual_df: pl.DataFrame, front_months: pl.DataFrame
) -> pl.DataFrame:
    """使用比例乘法复权构造连续合约序列。

    使用 Polars 向量化 join 代替逐行迭代，时间复杂度为 O(n)。
    """
    raw = create_continuous_raw(individual_df, front_months)
    roll_info = front_months.filter(pl.col("is_roll"))

    if len(roll_info) == 0:
        return raw.with_columns(pl.lit(1.0).alias("cumulative_ratio"))

    ratios_df = _compute_roll_ratios(individual_df, front_months)

    if len(ratios_df) == 0:
        return raw.with_columns(pl.lit(1.0).alias("cumulative_ratio"))

    # 复权只应用于每个换月日之前的日期，不包含换月日
    raw_with_ratios = raw.join(ratios_df, on="timestamp", how="left").with_columns(
        pl.col("ratio").fill_null(1.0)
    )

    # 反向累计求积，并位移一期以排除换月日
    raw_with_ratios = raw_with_ratios.with_columns(
        pl.col("ratio")
        .reverse()
        .cum_prod()
        .shift(1)
        .fill_null(1.0)
        .reverse()
        .alias("cumulative_ratio")
    )

    adjusted = raw_with_ratios.with_columns(
        [
            (pl.col("open") * pl.col("cumulative_ratio")).alias("adj_open"),
            (pl.col("high") * pl.col("cumulative_ratio")).alias("adj_high"),
            (pl.col("low") * pl.col("cumulative_ratio")).alias("adj_low"),
            (pl.col("close") * pl.col("cumulative_ratio")).alias("adj_close"),
        ]
    )

    return adjusted


# %%
es_continuous_ratio = create_continuous_ratio(es_individual, front_months)
ratio_first = es_continuous_ratio["cumulative_ratio"][0]
print(
    f"Ratio-adjusted: cumulative_ratio at the start of the series = {ratio_first:.4f} "
    f"(historical prices are scaled up by this factor)"
)
es_continuous_ratio.select(
    "timestamp", "close", "adj_close", "cumulative_ratio", "instrument_id"
).head(10)

# %% [markdown]
# ## 4. 对照检验
#
# 将自建序列与 Databento 预构建连续序列进行比较。
#
# 两者均使用基于成交量的换月识别，但日频聚合窗口、成交量交叉阈值等实现细节不同，
# 因此换月时点出现一至两天的差异属于预期情况。

# %%
es_databento = load_cme_futures(products=["ES"], tenors=[0], frequency="hourly", continuous=True)
print(f"DataBento continuous: {es_databento.shape}")
es_databento.head()

# %%
comparison = (
    es_continuous_raw.select("timestamp", pl.col("close").alias("our_close"))
    .join(
        es_databento.select("timestamp", pl.col("close").alias("databento_close")),
        on="timestamp",
        how="inner",
    )
    .with_columns(
        (pl.col("our_close") - pl.col("databento_close")).alias("diff"),
    )
)

mean_abs = comparison["diff"].abs().mean()
median_diff = comparison["diff"].median()
max_abs = comparison["diff"].abs().max()
large_diffs = comparison.filter(pl.col("diff").abs() > 1)

print(f"Hours compared: {len(comparison)}")
print(f"Mean absolute difference: ${mean_abs:.2f}")
print(f"Median signed difference:  ${median_diff:+.2f}")
print(f"Max absolute difference:   ${max_abs:.2f}")
print(
    f"Hourly bars with >$1 difference: {len(large_diffs)} ({100 * len(large_diffs) / len(comparison):.1f}%)"
)
comparison.describe()

# %%
print("Sample of bars with large differences:")
large_diffs.head(10)

# %% [markdown]
# 大部分差异来自换月时点不一致。如果本地成交量检测器比 Databento 提前或推迟一天换月，
# 两条序列在这些小时内会引用不同合约，期限之间的 contango 或 backwardation 价差随之形成
# 偏离。有符号差异的中位数接近 0，但平均绝对差异约为数十美元；当两种算法在换月日上
# 相差超过一天时，局部差异会更大。

# %% [markdown]
# ### 4.1 差异可视化

# %%
# 绘制两条序列
fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, subplot_titles=("Price Comparison", "Difference")
)

comp_pd = comparison.to_pandas()

fig.add_trace(
    go.Scatter(x=comp_pd["timestamp"], y=comp_pd["our_close"], name="Our Construction"),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(x=comp_pd["timestamp"], y=comp_pd["databento_close"], name="DataBento"), row=1, col=1
)
fig.add_trace(
    go.Scatter(x=comp_pd["timestamp"], y=comp_pd["diff"], name="Difference"), row=2, col=1
)

fig.update_layout(height=600, title="ES Continuous: Our Construction vs DataBento")
fig.show()

# %% [markdown]
# ## 5. 构造与检验辅助函数
#
# 构造逻辑可用于不同品种，但本书附带的 Databento 订阅只提供 ES 单合约数据；其余 29 个
# 品种只提供预构建连续序列。因此，将构造与检验封装为一个函数，并只对当前本地具有
# 单合约数据的 ES 应用。


# %%
def construct_and_validate(product: str) -> dict:
    """构造原始连续合约序列，并与供应商连续序列对照。"""
    individual = load_cme_futures(products=[product], frequency="hourly", continuous=False)
    fronts = identify_front_month(individual)
    continuous_raw = create_continuous_raw(individual, fronts)
    databento = load_cme_futures(
        products=[product], tenors=[0], frequency="hourly", continuous=True
    )
    cmp = continuous_raw.select("timestamp", pl.col("close").alias("our_close")).join(
        databento.select("timestamp", pl.col("close").alias("db_close")),
        on="timestamp",
        how="inner",
    )
    diff = (cmp["our_close"] - cmp["db_close"]).abs()
    return {
        "product": product,
        "rows": len(continuous_raw),
        "contracts_used": continuous_raw["instrument_id"].n_unique(),
        "validation_rows": len(cmp),
        "mean_abs_diff": float(diff.mean()),
        "max_abs_diff": float(diff.max()),
    }


# %%
validation_summary = pl.DataFrame([construct_and_validate("ES")])
print("Construction-vs-vendor validation (ES):")
validation_summary

# %% [markdown]
# ## 6. 生产数据流程
#
# 上述教学示例以单个品种说明换月识别与复权方法。生产流程如下：
#
# 1. **下载**：Databento 提供近月、次近月和次次近月的预换月小时频连续 OHLCV，写入
#    `data/futures/market/continuous/hourly/`；
# 2. **交易时段聚合**：[`05_futures_session_aggregation`](05_futures_session_aggregation.ipynb)
#    分配 CME 交易时段日期，并将小时 bar 聚合为日频 OHLCV，写入
#    `data/futures/market/continuous/daily/continuous_daily.parquet`；
# 3. **读取**：后续分析通过 `load_cme_futures()` 读取日频 Parquet。

# %% [markdown]
# ---
#
# ## 要点
#
# 1. 2016—2025 年 ES 的**成交量换月识别**共发现 **40 次换月**，与每年四个季度合约、
#    共十年的结构一致。换月窗口内，不同合约的日成交量领先地位可能反复变化，因此必须使用
#    禁止回切约束。
# 2. **跨期价差会混入单合约原始数据**：CME 同时提供单边合约与跨期价差。价差合约的价格
#    是月份间价差，约为 50 至 100 美元，而不是约 5,000 美元的指数水平。
#    `identify_front_month` 中的 `min_outright_price` 可防止高成交量价差被误选为近月合约。
# 3. ES 序列的 **Panama 加法复权**会给 2016 年最早价格增加约 **625 美元**，使样本起点
#    收盘价比原始报价高约 30%。这种方法保持换月前后的美元 P&L，但越往历史方向，
#    百分比收益率失真越明显。
# 4. 同一窗口的**比例乘法复权**在样本起点累计比例约为 **1.11**，即放大约 11%。
#    整个窗口的百分比收益率保持正确，适用于 IC、动量特征和统计分析。
# 5. 与 Databento 连续序列对照，共有 2,581 个按日对齐的 bar：**平均绝对差异约 27 美元**，
#    **有符号差异中位数约 2.50 美元**，相对于约 3,800 美元的平均价格接近于零。其中
#    2,444 个 bar 的差异超过 1 美元，多数只差几美元，**最大绝对差异约 583 美元**。
#    差异几乎全部来自换月时点不一致。两种算法若相差一天，就会在若干小时内引用不同合约。
#    有符号差异中位数接近零，说明两种方法都没有系统性高估或低估。
#
# ### 复权方法选择
# | 用途 | 推荐方法 | 原因 |
# |----------|-------------------|--------|
# | 回测 P&L | Panama 加法复权 | 保持换月前后的美元盈亏连续 |
# | 统计分析 | 比例复权 | 准确保留百分比收益率 |
# | 实盘交易 | 原始价格 + 头寸管理 | 在执行层处理移仓换月 |
#
# ### 后续内容
#
# - **第 8 章**：基于连续合约构造 Carry 和动量特征。
# - **第 16 章**：使用复权 P&L 进行回测。
