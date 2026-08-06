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
# # 期货交易时段聚合：从小时频到日频
#
# **Docker 镜像**：`ml4t`
#
# **研究目的**：把 Databento 的 UTC 小时频连续期货 bar 转换为按交易时段划分的日频 bar，
# 以美国中部时间下午 4 点作为 CME 交易日边界，并使用比例后复权消除换月造成的价格跳空。
#
# **学习目标**：
#
# - 理解 CME 交易时段日期为何不同于 UTC 日历日期，以及周日晚间的 bar 为何归入周一。
# - 对连续合约应用比例乘法后复权，保持换月前后百分比收益率的连续性。
# - 将 30 个品种、三个期限（近月、次近月、次次近月）的小时 bar 聚合为交易时段正确的
#   日频 OHLCV。
#
# **对应章节**：§2.2“各资产类别的市场数据版图”中的期货部分；不同复权方法的比较见
# `06_futures_continuous`。
#
# **前置条件**：`data` 包已加入 `PYTHONPATH`；小时频连续合约 Parquet 数据已存放在
# `ML4T_DATA_PATH/futures/market/continuous/`。比例复权与 Panama 复权的教学说明见
# [`06_futures_continuous`](06_futures_continuous.ipynb)。

# %%
"""按 CME 交易时段将小时频期货数据聚合为日频 bar。"""

import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from data import load_cme_futures
from utils import ML4T_DATA_PATH
from utils.paths import get_chapter_dir

# 交易时段日频数据的输出路径。默认写入本章目录；设置 `WRITE_TO_DATA=1` 后，
# 将标准日频 Parquet 写入 `ML4T_DATA_PATH`，供后续 notebook 使用。
WRITE_TO_DATA = os.environ.get("WRITE_TO_DATA", "0") == "1"
OUTPUT_DIR = (
    ML4T_DATA_PATH / "futures" / "market" / "continuous" / "daily"
    if WRITE_TO_DATA
    else get_chapter_dir(2) / "output" / "futures_daily"
)


# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值

# %% [markdown]
# ## 1. CME 交易时段边界
#
# ### 交易时段定义
#
# CME Globex 采用以下时间安排：
# - **开盘**：美国中部时间周日下午 5 点，对应周一交易时段；
# - **收盘**：美国中部时间下午 4 点，以收盘日确定交易时段日期；
# - **每日维护**：美国中部时间下午 4 至 5 点，休市 1 小时。
#
# ### 为什么不能按 UTC 日历日聚合
#
# 若按 UTC 午夜划分日历日，同一个交易时段会被拆到两天，生成错误的日频 bar：
#
# | 聚合方式 | 周日 23:00 UTC | 周一 15:00 UTC |
# |----------|------------------|-----------------|
# | **日历日（错误）** | 周日 | 周一 |
# | **CME 交易时段（正确）** | 周一 | 周一 |
#
# 两个 bar 都属于周一交易时段，该时段在周一美国中部时间下午 4 点结束。

# %%
# 时区常量
CT = ZoneInfo("America/Chicago")
UTC = ZoneInfo("UTC")

# CME 交易时段在美国中部时间下午 4 点结束
SESSION_END_HOUR_CT = 16  # 16:00


def assign_cme_session_date(ts: datetime) -> datetime:
    """
    为 UTC 时间戳分配 CME 交易时段日期。

    交易时段日期取该时段结束时的日期，即美国中部时间下午 4 点所在日期。
    周日 23:00 UTC 的 bar 属于周一交易时段。

    CME 在周五美国中部时间下午 4 点收盘，周日下午 5 点重新开盘。
    周五下午 4 点后的 bar 仍归入周五，不能滚入周六。

    参数：
        ts：UTC 时间戳

    返回：
        交易时段日期，类型为不含时间部分的 date
    """
    # 转换为美国中部时间
    ts_ct = ts.astimezone(CT)

    # 下午 4 点后通常归入下一交易日
    if ts_ct.hour >= SESSION_END_HOUR_CT:
        candidate = ts_ct.date() + timedelta(days=1)
        # 周五下午 4 点后仍保留为周五，因为不存在周六交易时段
        # isoweekday：周一=1，周五=5，周六=6
        if candidate.isoweekday() == 6:  # 周六
            candidate = ts_ct.date()  # 保留为周五
        session_date = candidate
    else:
        session_date = ts_ct.date()

    return session_date


# %%
# 快速检查
test_times = [
    datetime(2024, 1, 7, 23, 0, tzinfo=UTC),  # 周日 23:00 UTC = 周日 17:00 CT -> 周一
    datetime(2024, 1, 8, 15, 0, tzinfo=UTC),  # 周一 15:00 UTC = 周一 09:00 CT -> 周一
    datetime(2024, 1, 8, 22, 0, tzinfo=UTC),  # 周一 22:00 UTC = 周一 16:00 CT -> 周二
    datetime(
        2024, 1, 12, 22, 0, tzinfo=UTC
    ),  # 周五 22:00 UTC = 周五 16:00 CT -> 周五，而非周六
]

print("Session Assignment Examples:")
for ts in test_times:
    ts_ct = ts.astimezone(CT)
    session = assign_cme_session_date(ts)
    print(f"  {ts} ({ts_ct.strftime('%a %I:%M %p CT')}) -> Session: {session}")

# %% [markdown]
# ## 2. 读取小时频连续合约数据
#
# 从 Databento 小时频数据中读取全部品种与期限。

# %%
hourly = load_cme_futures(continuous=True, frequency="hourly")
products = sorted(hourly["product"].unique().to_list())

print(f"Loaded {len(hourly):,} hourly bars")
print(f"Products: {hourly['product'].n_unique()}")
print(f"Tenors: {sorted(hourly['tenor'].unique().to_list())}")
print(f"Date range: {hourly['timestamp'].min()} to {hourly['timestamp'].max()}")
print(f"Available products: {', '.join(products)}")

# %%
hourly.filter(pl.col("product") == "ES").select(
    "timestamp", "product", "tenor", "open", "high", "low", "close", "volume"
).head(10)

# %% [markdown]
# ## 3. 分配交易时段日期
#
# 使用 Polars 表达式高效生成 `session_date` 列。

# %%
# 使用 Polars 向量化分配交易时段日期：先转换为美国中部时间，再判断小时是否大于等于 16


def add_session_date(df: pl.DataFrame) -> pl.DataFrame:
    """根据 CME 交易时段边界添加 `session_date` 列。

    周五美国中部时间下午 4 点后的 bar 仍归入周五，因为 CME 没有周六交易时段。
    """
    return (
        df.with_columns(pl.col("timestamp").dt.convert_time_zone("America/Chicago").alias("ts_ct"))
        .with_columns(
            pl.col("ts_ct").dt.date().alias("_ct_date"),
            (pl.col("ts_ct").dt.hour() >= SESSION_END_HOUR_CT).alias("_after_close"),
            # isoweekday：周一=1，周五=5，周六=6，周日=7
            (pl.col("ts_ct").dt.weekday() == 5).alias("_is_friday"),
        )
        .with_columns(
            # 下午 4 点后归入下一日；周五例外，因为没有周六交易时段
            pl.when(pl.col("_after_close") & ~pl.col("_is_friday"))
            .then(pl.col("_ct_date") + pl.duration(days=1))
            .otherwise(pl.col("_ct_date"))
            .alias("session_date")
        )
        .drop("ts_ct", "_ct_date", "_after_close", "_is_friday")
    )


# %%
hourly_with_sessions = add_session_date(hourly)

print("Session dates assigned (ES sample):")
hourly_with_sessions.filter(pl.col("product") == "ES").select(
    "timestamp", "session_date", "product", "tenor", "close", "volume"
).head(15)

# %% [markdown]
# 检查 ES 近月合约的一个日历日：`timestamp < 2024-01-08 22:00 UTC` 的 bar 对应
# `session_date=2024-01-08`；22:00 UTC，即 16:00 CT 收盘时刻及之后的 bar，对应
# `session_date=2024-01-09`。

# %%
(
    hourly_with_sessions.filter(
        (pl.col("product") == "ES")
        & (pl.col("tenor") == 0)
        & (pl.col("timestamp").dt.date() == pl.lit("2024-01-08").str.to_date())
    )
    .sort("timestamp")
    .select("timestamp", "session_date", "close", "volume")
)

# %% [markdown]
# ## 3b. 比例后复权
#
# Databento 连续合约**未经复权**，换月时的价格跳空会产生虚假收益，例如 2020 年 3 月
# ES 的 −11.08% 人工跳空。这里使用 `instrument_id` 识别换月点，并进行**比例乘法后复权**：
#
# 1. 识别相邻小时 bar 之间 `instrument_id` 发生变化的位置；
# 2. 在每个换月点计算比例 = 新合约开盘价 / 旧合约收盘价；
# 3. 从当前向历史方向累乘比例，最近价格保持不变；
# 4. 将全部 OHLC 价格乘以累计比例。
#
# 比例复权能够保留**百分比收益率**，这是计算 IC、动量特征和执行回测的前提。Panama 加法复权
# 会扭曲较早数据的收益率；对累计调整幅度较大的商品，还可能产生负价格。
#
# 各复权方法的教学说明见 [`06_futures_continuous`](06_futures_continuous.ipynb)。

# %%
# 按 `(product, tenor)` 排序并识别换月
hourly_sorted = hourly_with_sessions.sort(["product", "tenor", "timestamp"])

# 在每个 `(product, tenor)` 组内识别 `instrument_id` 变化
hourly_sorted = hourly_sorted.with_columns(
    pl.col("instrument_id").shift(1).over("product", "tenor").alias("_prev_instrument_id"),
    pl.col("close").shift(1).over("product", "tenor").alias("_prev_close"),
)

# 换月点为 `instrument_id` 发生变化的位置；排除每组首行
rolls = hourly_sorted.filter(
    pl.col("_prev_instrument_id").is_not_null()
    & (pl.col("instrument_id") != pl.col("_prev_instrument_id"))
)

# 比例 = 新合约开盘价 / 旧合约收盘价，使用相邻小时 bar
roll_ratios = rolls.select(
    "product",
    "tenor",
    "timestamp",
    (pl.col("open") / pl.col("_prev_close")).alias("ratio"),
)

print(f"Roll transitions detected: {len(roll_ratios)}")
print(f"Products with rolls: {roll_ratios['product'].n_unique()}")

es_rolls = roll_ratios.filter(pl.col("product") == "ES").sort("timestamp")
print(f"ES roll ratios ({len(es_rolls)} rolls):")
es_rolls.select("timestamp", "ratio").head(10)

# %% [markdown]
# ### 比例后复权函数
#
# 对每个 `(product, tenor)` 组向历史方向递推并累乘换月比例，得到全部 OHLC 价格的累计乘数。


# %%
def ratio_adjust(group: pl.DataFrame) -> pl.DataFrame:
    """对单个 `(product, tenor)` 组应用比例后复权。"""
    group = group.sort("timestamp")

    # 取得当前组的换月比例
    group_rolls = roll_ratios.filter(
        (pl.col("product") == group["product"][0]) & (pl.col("tenor") == group["tenor"][0])
    ).select("timestamp", "ratio")

    if len(group_rolls) == 0:
        return group.with_columns(pl.lit(1.0).alias("_cumulative_ratio"))

    # 合并换月比例
    group = group.join(group_rolls, on="timestamp", how="left").with_columns(
        pl.col("ratio").fill_null(1.0)
    )

    # 累计比例为全部未来换月比例的乘积，即反向 cumprod。
    # 换月前的 bar 需要乘以该比例；换月当期及之后不调整。
    n = len(group)
    ratios = group["ratio"].to_numpy()
    adj = np.ones(n)
    cumulative = 1.0
    for i in range(n - 1, -1, -1):
        adj[i] = cumulative
        if ratios[i] != 1.0:
            cumulative *= ratios[i]

    return group.with_columns(pl.Series("_cumulative_ratio", adj)).drop("ratio")


# %%
# 逐组应用复权
adjusted_groups = []
products_tenors = hourly_sorted.select("product", "tenor").unique().sort("product", "tenor")
n_groups = len(products_tenors)

for i, row in enumerate(products_tenors.iter_rows(named=True)):
    group = hourly_sorted.filter(
        (pl.col("product") == row["product"]) & (pl.col("tenor") == row["tenor"])
    )
    adjusted = ratio_adjust(group)
    adjusted_groups.append(adjusted)
    if (i + 1) % 30 == 0 or i == n_groups - 1:
        print(f"  Adjusted {i + 1}/{n_groups} groups")

hourly_adjusted = pl.concat(adjusted_groups)

# 对 OHLC 应用比例乘法复权，而不是加法调整
hourly_adjusted = hourly_adjusted.with_columns(
    (pl.col("open") * pl.col("_cumulative_ratio")).alias("open"),
    (pl.col("high") * pl.col("_cumulative_ratio")).alias("high"),
    (pl.col("low") * pl.col("_cumulative_ratio")).alias("low"),
    (pl.col("close") * pl.col("_cumulative_ratio")).alias("close"),
)

print(f"\nRatio adjustment applied to {len(hourly_adjusted):,} hourly bars")

# 查看 ES 近月合约的复权幅度
es_adj = hourly_adjusted.filter((pl.col("product") == "ES") & (pl.col("tenor") == 0)).sort(
    "timestamp"
)
print(
    f"ES front month cumulative ratio range: "
    f"{es_adj['_cumulative_ratio'].min():.4f} to {es_adj['_cumulative_ratio'].max():.4f}"
)

# 后续聚合使用已复权数据
hourly_with_sessions = hourly_adjusted.drop(
    "_prev_instrument_id", "_prev_close", "_cumulative_ratio"
)

# %% [markdown]
# ## 4. 聚合为日频 OHLCV
#
# 按交易时段边界将小时 bar 聚合为日频：
# - **Open**：第一个 bar 的复权开盘价；
# - **High**：复权最高价的最大值；
# - **Low**：复权最低价的最小值；
# - **Close**：最后一个 bar 的复权收盘价；
# - **Volume**：全部成交量之和。

# %%
# 按 `session_date`、`product` 和 `tenor` 聚合为日频
daily = (
    hourly_with_sessions.sort(["product", "tenor", "timestamp"])
    .group_by(["session_date", "product", "tenor"])
    .agg(
        [
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
            pl.len().alias("bar_count"),
            pl.col("timestamp").min().alias("session_start"),
            pl.col("timestamp").max().alias("session_end"),
        ]
    )
    .sort(["product", "tenor", "session_date"])
)

print(f"Daily bars: {len(daily):,}")
print(f"Products: {daily['product'].n_unique()}")
print(f"Session date range: {daily['session_date'].min()} to {daily['session_date'].max()}")

# %%
es_daily = daily.filter((pl.col("product") == "ES") & (pl.col("tenor") == 0))
print("ES front month daily bars (first 20 sessions):")
es_daily.select("session_date", "open", "high", "low", "close", "volume", "bar_count").head(20)

# %% [markdown]
# ## 5. 检验聚合结果
#
# 检查日频聚合是否正确：
# - 每个完整交易时段应约有 23 个 bar，对应 23 小时交易日；
# - OHLC 关系应满足 Low ≤ Open/Close ≤ High。

# %%
bar_counts = daily.group_by("bar_count").len().sort("bar_count")
typical_sessions = daily.filter(pl.col("bar_count").is_between(20, 24))
print(f"Typical sessions (20-24 bars): {len(typical_sessions):,} / {len(daily):,}")
print("Bar counts per session:")
bar_counts

# %%
# 检查 OHLC 不变量
ohlc_check = daily.with_columns(
    [
        (pl.col("low") <= pl.col("open")).alias("low_le_open"),
        (pl.col("low") <= pl.col("close")).alias("low_le_close"),
        (pl.col("high") >= pl.col("open")).alias("high_ge_open"),
        (pl.col("high") >= pl.col("close")).alias("high_ge_close"),
    ]
)

print("OHLC Invariant Check:")
for col in ["low_le_open", "low_le_close", "high_ge_open", "high_ge_close"]:
    pct = ohlc_check[col].mean() * 100
    status = "[OK]" if pct > 99.9 else "[FAIL]"
    print(f"  {status} {col}: {pct:.2f}%")

# %% [markdown]
# ## 6. 数据覆盖概览
#
# 按品种汇总日频数据覆盖情况。

# %%
# 按品种统计覆盖情况
coverage = (
    daily.group_by("product")
    .agg(
        [
            pl.col("session_date").min().alias("start_date"),
            pl.col("session_date").max().alias("end_date"),
            pl.len().alias("total_bars"),
            pl.col("tenor").n_unique().alias("tenors"),
        ]
    )
    .sort("product")
)

print("Daily data coverage by product:")
coverage

# %%
tenor_coverage = (
    daily.group_by("tenor")
    .agg(
        pl.col("product").n_unique().alias("products"),
        pl.len().alias("total_bars"),
    )
    .sort("tenor")
)
print("Coverage by tenor:")
tenor_coverage

# %% [markdown]
# ## 7. 保存日频数据
#
# 保存按交易时段聚合的日频数据，供后续使用。

# %%
# 创建输出目录
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 保存合并后的日频文件
output_path = OUTPUT_DIR / "continuous_daily.parquet"
daily.write_parquet(output_path)
print(f"Saved: {output_path}")
print(f"Size: {output_path.stat().st_size / 1e6:.1f} MB")

# %%
# 同时按品种分别保存，便于读取
per_product_dir = OUTPUT_DIR / "by_product"
per_product_dir.mkdir(exist_ok=True)

for product in products:
    product_df = daily.filter(pl.col("product") == product)
    product_path = per_product_dir / f"{product}.parquet"
    product_df.write_parquet(product_path)

print(f"\nSaved per-product files to: {per_product_dir}/")
print(f"Products: {len(products)}")

# %% [markdown]
# ## 8. 使用日频数据
#
# 日频数据现在可通过 `load_cme_futures()` 读取；`daily` 是默认频率。该 loader 定义在
# `data/__init__.py`，后续章节可直接调用。

# %%
es_nq_2024 = (
    pl.read_parquet(OUTPUT_DIR / "continuous_daily.parquet")
    .filter(
        pl.col("product").is_in(["ES", "NQ"])
        & (pl.col("tenor") == 0)
        & (pl.col("session_date") >= pl.lit("2024-01-01").str.to_date())
        & (pl.col("session_date") <= pl.lit("2024-12-31").str.to_date())
    )
    .sort("session_date", "product")
)
print(f"ES + NQ front month, 2024: {len(es_nq_2024)} daily bars")
es_nq_2024.head(10)

# %% [markdown]
# ## 要点
#
# 1. **CME 交易时段在美国中部时间下午 4 点结束**，不是在 UTC 午夜结束。交易时段日期取
#    收盘所在日期，因此周日晚间交易属于周一交易时段。
# 2. **样本包含 30 个品种、3 个期限，共 5,463,741 个小时 bar**。聚合后得到 312,859 个
#    日频 bar，覆盖 2011-01-03 至 2025-12-31。
# 3. 聚合前按 `(product, tenor)` 应用**比例后复权**。ES 近月合约经历 427 次换月，
#    累计比例范围为 0.87—1.16，从而保持换月前后百分比收益率连续。
# 4. **完整交易时段包含 23 个小时 bar**，即 23 小时交易日；在 bar 数分布中，23 个 bar
#    的组远多于其他情况。较短交易时段主要来自节假日、成交稀疏的远月合约和不完整交易日。
# 5. 聚合后的日频 bar 在四项检查中，**OHLC 不变量成立率均为 100%**。
#
# ## 后续内容
#
# - [`06_futures_continuous`](06_futures_continuous.ipynb)：换月识别，以及 Panama、
#   日历等其他调整方法。
# - **第 8 章**：基于日频期货数据进行特征工程。
# - **第 16 章**：使用交易时段正确的收益率进行回测。
