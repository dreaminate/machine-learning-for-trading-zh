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
# # 慢变量特征与背景：基本面、宏观、日历
#
# **第 8 章：特征工程**
# **对应正文**：第 8.4 节 - 上下文与慢变量特征
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 本 notebook 介绍为更快信号提供背景的**慢变量特征**：
#
# 1. **基本面**：根据财务报表构建 value、quality、growth 因子
# 2. **宏观**：经济指标、收益率曲线、信用利差与风险 regime
# 3. **日历**：用于季节性形态的周期编码
#
# ## 核心原则
#
# 慢变量更新频率较低，可能按季度、月度或既定日程更新，
# 但用于调节日频决策。核心约束是**数据完整性**：
# 每条观测只能反映决策时点已经可知的信息。
#
# ## 数据使用原则
#
# 所有示例均使用**真实数据**，包括 SEC XBRL 和 FRED 宏观数据。
#
# ## 参考文献
#
# - Fama and French (1992, 1993): Value, size, profitability factors
# - Cochrane (2011): "Presidential Address: Discount Rates" — factor zoo
# - Harvey, Liu, and Zhu (2016): "...and the Cross-Section of Expected Returns"
#
# ## 案例研究映射
#
# | 案例研究 | 相关特征 |
# |------------|-------------------|
# | ETF（`etfs`） | 日历编码、宏观 regime |
# | US Firm Characteristics（`us_firm_characteristics`） | 全部基本面因子 |
# | S&P 500 Equity+Options（`sp500_equity_option_analytics`） | 宏观 + VIX regime |

# %%
"""慢变量与背景：用于调节更快信号的基本面、宏观和日历特征。"""

from __future__ import annotations

import warnings
from datetime import date, datetime, timedelta

import polars as pl

warnings.filterwarnings("ignore")

from data import load_macro as _load_macro_canonical
from data import load_sec_xbrl_fundamentals

# %% tags=["parameters"]
SEED = 42
CALENDAR_START_DATE = "2015-01-01"

# %% [markdown]
# ---
#
# # 第一部分：基本面因子
#
# 基本面因子按季度更新，但会影响日频交易决策。
#
# **主要难点**：
# - Point-in-time 正确性：使用公告日期而不是报告期末日期
# - 前向填充到日频
# - 两次公告之间的因子陈旧性

# %% [markdown]
# ## 1.1 加载基本面数据
#
# ### 适用范围：用于演示构造机制的脚手架，不是真实数据 value 流水线
#
# `load_fundamentals()` 读取 SEC XBRL 申报。XBRL 发布 book equity、earnings、
# operating cash flow、capex 等会计数据，但**不发布**市值；市值需要根据公告日
# 的市场价格计算。为使下方 value 因子单元只依赖 XBRL 输出也可执行，
# 本 notebook 近似使用 `market_cap = 2 × book_value`。该值只是**脚手架**，
# 用于让 `compute_value_factors()` 展示 book-to-market、earnings yield
# 和 cash-flow yield 的构造机制，所得数值**不是真实数据因子值**。
#
# 防前视安全的真实数据版本会在公告日将 XBRL 基本面与日频复权价格合并，
# 并遵守 point-in-time 纪律。该版本见 `us_firm_characteristics` 案例，
# 使用 `data/equities/loader.py` 中的 `load_firm_characteristics()` loader。
# 生产版本参见第 11 章案例流水线 `case_studies/us_firm_characteristics/`
# 和 Chen-Pelger-Zhu（2020）面板。

# %%
# 分母安全常数，供全部因子计算使用
EPSILON = 1e-10


# %%
# 将小写 us-gaap 概念映射为后续使用的短名称
# XBRL loader 为每个 us-gaap 概念提供一个小写字段
_XBRL_RENAMES = {
    "stockholdersequity": "book_value",
    "netincomeloss": "earnings",
    "revenues": "revenue",
    "netcashprovidedbyusedinoperatingactivities": "operating_cf",
    "longtermdebt": "total_debt",
    "paymentstoacquirepropertyplantandequipment": "capex",
}


def load_fundamentals() -> pl.DataFrame:
    """加载 SEC XBRL 基本面数据，并统一为适合计算因子的字段名。

    注意：由于 XBRL 不发布市值，`market_cap` 仍使用 2× book value 的脚手架近似。
    生产系统应在公告日与实际价格数据合并。
    """
    df = load_sec_xbrl_fundamentals().rename(_XBRL_RENAMES)

    # `assets` 保留小写概念名；为后续代码添加别名
    df = df.with_columns(
        [
            # 市值近似；仅作脚手架，因为 XBRL 不包含市值
            (pl.col("book_value") * 2.0).alias("market_cap"),
            pl.col("assets").alias("total_assets"),
        ]
    )

    # 应计项：earnings - operating CF
    if "operating_cf" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("operating_cf").is_not_null())
            .then(pl.col("earnings") - pl.col("operating_cf"))
            .otherwise(0.0)
            .alias("accruals")
        )

    return df


fundamentals = load_fundamentals()
print(f"Fundamental data: {len(fundamentals):,} rows, {fundamentals['symbol'].n_unique()} symbols")
fundamentals.head(5)

# %% [markdown]
# ## 1.2 Value 因子
#
# Value 因子用于识别相对于基本面折价交易的股票。
#
# > **提醒**：以下每个因子的分母都包含 `market_cap`，而该字段使用第 1.1 节
# > `2 × book_value` 的脚手架值。本单元只演示 book-to-market、earnings yield
# > 和 cash-flow yield 的*构造*；所得*数值*不是真实数据因子值。
# > 生产版本见 `us_firm_characteristics` 案例。


# %%
def compute_value_factors(df: pl.DataFrame) -> pl.DataFrame:
    """
    计算 value 因子，并截断分母以保证数值安全。
    """
    return df.with_columns(
        [
            # 账面市值比（Book-to-Market）
            (pl.col("book_value") / pl.col("market_cap").clip(EPSILON, None)).alias(
                "book_to_market"
            ),
            # 盈利收益率（Earnings Yield）
            (pl.col("earnings") / pl.col("market_cap").clip(EPSILON, None)).alias("earnings_yield"),
            # 现金流收益率（Cash Flow Yield）
            (pl.col("operating_cf") / pl.col("market_cap").clip(EPSILON, None)).alias("cf_yield"),
            # 自由现金流收益率（FCF Yield）
            (
                (pl.col("operating_cf") - pl.col("capex"))
                / pl.col("market_cap").clip(EPSILON, None)
            ).alias("fcf_yield"),
        ]
    )


value_df = compute_value_factors(fundamentals)
print("Value factors computed:")
value_df.select(["symbol", "fiscal_quarter_end", "book_to_market", "earnings_yield"]).tail(10)

# %% [markdown]
# **结果解读**：book-to-market 为 0.5，表示股票价格约为账面价值的 2 倍，
# 市场给予较高无形资产或增长溢价。Earnings yield 是 P/E 的倒数，
# 取值越高越偏向 value 风格。

# %% [markdown]
# ## 1.3 Quality 因子
#
# Quality 因子用于识别财务状况稳健的公司。


# %%
def compute_quality_factors(df: pl.DataFrame) -> pl.DataFrame:
    """
    在保证分母安全的前提下计算 quality 因子。
    """
    return df.with_columns(
        [
            # 净资产收益率（ROE）
            (pl.col("earnings") / pl.col("book_value").clip(EPSILON, None)).alias("roe"),
            # 总资产收益率（ROA）
            (pl.col("earnings") / pl.col("total_assets").clip(EPSILON, None)).alias("roa"),
            # Accruals ratio；越低表示质量越好
            (pl.col("accruals") / pl.col("total_assets").clip(EPSILON, None)).alias(
                "accruals_ratio"
            ),
            # 杠杆率（Leverage）
            (pl.col("total_debt") / pl.col("total_assets").clip(EPSILON, None)).alias(
                "debt_to_assets"
            ),
        ]
    )


quality_df = compute_quality_factors(value_df)
print("Quality factors computed:")
quality_df.select(["symbol", "fiscal_quarter_end", "roe", "roa", "accruals_ratio"]).tail(10)

# %% [markdown]
# ## 1.4 使用正确 ASOF Join 对齐日频数据
#
# **注意**：两个 DataFrame 都必须按 join key 排序。
#
# ```python
# # 错误：只按日期排序
# daily_df.join_asof(fundamental_df.sort("timestamp"), on="timestamp")
#
# # 正确：两个数据框都按 [symbol, date] 排序
# daily_df.sort(["symbol", "timestamp"]).join_asof(
#     fundamental_df.sort(["symbol", "announcement_date"]),
#     left_on="timestamp",
#     right_on="announcement_date",
#     by="symbol",
# )
# ```


# %%
def align_factors_to_daily(
    factor_df: pl.DataFrame,
    daily_dates: pl.DataFrame,
    announcement_col: str = "announcement_date",
) -> pl.DataFrame:
    """
    使用 ASOF join 将季度因子对齐到日频。

    注意：两个数据框都必须按 join key 排序。
    """
    # 确保两个数据框都已排序；join_asof 要求如此
    factor_sorted = factor_df.sort(["symbol", announcement_col])
    daily_sorted = daily_dates.sort(["symbol", "timestamp"])

    # ASOF join：每个交易日取得最近已公告数据
    aligned = daily_sorted.join_asof(
        factor_sorted,
        left_on="timestamp",
        right_on=announcement_col,
        by="symbol",
        strategy="backward",
    )

    return aligned


# 创建日频日期，演示对齐
symbols = quality_df["symbol"].unique().to_list()
daily_dates = (
    pl.DataFrame(
        {"timestamp": pl.date_range(date(2024, 1, 1), date(2024, 12, 31), "1d", eager=True)}
    )
    .filter(pl.col("timestamp").dt.weekday() < 5)  # 工作日
    .join(pl.DataFrame({"symbol": symbols}), how="cross")
)

aligned = align_factors_to_daily(
    quality_df.select(
        ["symbol", "announcement_date", "fiscal_quarter_end", "roe", "book_to_market"]
    ),
    daily_dates,
)

print(f"Daily aligned: {len(aligned):,} rows")
aligned.filter(pl.col("symbol") == symbols[0]).head(10)

# %% [markdown]
# ### 1.5 虚假样本量提示
#
# 将季度数据前向填充到日频，会夸大表观样本量。
# 每条唯一基本面观测会出现约 63 次，即一个季度的交易日数，
# 但这些记录携带的是同一份信息。

# %%
# 比较唯一基本面观测数与日频总行数
if len(aligned) > 0:
    n_daily = len(aligned)
    # 用唯一 `(symbol, fiscal_quarter_end)` 组合近似唯一观测数
    n_unique = (
        aligned.drop_nulls(["fiscal_quarter_end"])
        .select(["symbol", "fiscal_quarter_end"])
        .unique()
        .shape[0]
    )
    inflation_ratio = n_daily / max(n_unique, 1)

    print(f"Daily rows:           {n_daily:,}")
    print(f"Unique observations:  {n_unique:,}")
    print(f"Inflation ratio:      {inflation_ratio:.0f}x")
    print(
        "\nEach fundamental observation is repeated ~63 times via forward-fill."
        "\nThis inflates t-statistics if not accounted for."
        "\nSee Section 7.2 on uniqueness weighting for the correction."
    )

# %% [markdown]
# ---
#
# # 第二部分：宏观特征
#
# 宏观数据包含日频、周频、月频与季频等混合频率。
#
# **主要考虑因素**：
# - **Publication lag**：月频数据通常延迟 2-4 周发布
# - **Revisions**：初值经常修订
# - **谨慎前向填充**：设置期限，避免使用过度陈旧的数据

# %% [markdown]
# ## 2.1 加载宏观数据
#
# > **Publication lag 提示**：宏观数据存在明显发布延迟。
# > 保守做法是将月频数据至少滞后 30 天。


# %%
macro = _load_macro_canonical()
print(f"Macro data: {len(macro):,} rows")
print(f"Columns: {[c for c in macro.columns if c != 'timestamp'][:10]}")

# %% [markdown]
# ## 2.2 考虑 Publication Lag 的趋势特征
#
# > **保守滞后**：月频数据增加 30 天滞后，确保数据在交易日确实已经可得。


# %%
def create_macro_trend_features(
    df: pl.DataFrame,
    cols: list[str],
    windows: list[int] = [21, 63, 252],
    conservative_lag: int = 0,  # 为处理发布延迟而设置的滞后天数
) -> pl.DataFrame:
    """
    根据宏观数据创建趋势特征。

    参数：
        df：宏观数据
        cols：待处理字段
        windows：滚动窗口长度
        conservative_lag：为防止发布时间泄漏而设置的滞后天数
    """
    # 如有指定，应用保守滞后
    if conservative_lag > 0:
        lag_exprs = [
            pl.col(c).shift(conservative_lag).alias(f"{c}_lagged") for c in cols if c in df.columns
        ]
        df = df.with_columns(lag_exprs)
        cols = [f"{c}_lagged" for c in cols if c in df.columns]

    feature_exprs = []
    for col in cols:
        if col not in df.columns:
            continue

        for w in windows:
            # Z-score 标准分
            feature_exprs.append(
                (
                    (pl.col(col) - pl.col(col).rolling_mean(w))
                    / pl.col(col).rolling_std(w).clip(EPSILON, None)
                ).alias(f"{col}_zscore_{w}d")
            )
            # 变化率
            feature_exprs.append(pl.col(col).pct_change(w).alias(f"{col}_roc_{w}d"))

    return df.with_columns(feature_exprs)


# 应用于 VIX；VIX 为日频，无需滞后
daily_cols = ["vixcls", "dgs10", "t10y2y"]
macro_features = create_macro_trend_features(
    macro,
    [c for c in daily_cols if c in macro.columns],
    windows=[21, 63],
)

print(f"Macro features: {len(macro_features.columns)} columns")

# %% [markdown]
# **结果解读**：宏观数据 Z-score 衡量当前指标相对于近期历史是否异常。
# VIX Z-score 为 +2，表示恐慌程度高于过去 21 日或 63 日的常见水平，
# 会影响 momentum 和 carry 信号表现。

# %% [markdown]
# ## 2.3 正确前向填充月频特征
#
# **要求**：计算同比和 3 个月变化时，使用前向填充后的版本，而不是原始月频值。


# %%
def create_monthly_features(
    df: pl.DataFrame,
    monthly_cols: list[str],
    conservative_lag: int = 30,  # 月频数据发布延迟
) -> pl.DataFrame:
    """
    根据月频宏观数据创建特征。

    变化计算使用前向填充版本，并对发布延迟应用保守滞后。
    """
    feature_exprs = []

    for col in monthly_cols:
        if col not in df.columns:
            continue

        # 设置期限进行前向填充，避免使用过度陈旧的数据
        ffill_col = f"{col}_ffill"
        df = df.with_columns(
            pl.col(col).shift(conservative_lag).forward_fill(limit=45).alias(ffill_col)
        )

        # 同比变化；使用前向填充且已滞后的版本
        feature_exprs.append(pl.col(ffill_col).pct_change(252).alias(f"{col}_yoy"))
        # 3 个月变化
        feature_exprs.append(pl.col(ffill_col).pct_change(63).alias(f"{col}_3m_chg"))

    if feature_exprs:
        df = df.with_columns(feature_exprs)

    return df


# 示例：月频失业率
if "unrate" in macro.columns:
    macro_features = create_monthly_features(macro_features, ["unrate"], conservative_lag=30)

# %% [markdown]
# ## 2.4 Relative Value 特征
#
# **命名要求**：滚动中位数不等于分位数排名，必须准确区分。


# %%
def create_relative_value_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    使用准确命名创建 relative value 特征。

    注意：rolling_median 不是分位数排名，而是中位数。
    分位数排名应为 `rank(current) / count`，使用 0-100 标度。
    """
    feature_exprs = []

    # Credit spread，如数据可用
    if "bamlc0a0cm" in df.columns:
        feature_exprs.append(pl.col("bamlc0a0cm").alias("credit_spread"))

    # Term spread，如数据可用
    if "t10y2y" in df.columns:
        feature_exprs.append(pl.col("t10y2y").alias("term_spread"))

    if feature_exprs:
        df = df.with_columns(feature_exprs)

    # 滚动中位数；不是 percentile，命名必须准确
    median_cols = ["vixcls", "credit_spread", "term_spread"]
    median_exprs = [
        pl.col(c).rolling_median(252).alias(f"{c}_rolling_median_252d")
        for c in median_cols
        if c in df.columns
    ]

    if median_exprs:
        df = df.with_columns(median_exprs)

    return df


macro_features = create_relative_value_features(macro_features)

# %% [markdown]
# ## 2.4b 收益率曲线斜率特征
#
# 收益率曲线斜率，即 10Y-2Y spread，以 `t10y2y` 加载。
# 正文还要求进行额外处理：使用 5 日 EMA 平滑，并计算 250 日 Z-score，
# 衡量相对于近期 regime 的位置。

# %%
# 收益率曲线斜率：EMA 平滑 + 滚动 Z-score
macro_features = macro_features.with_columns(
    pl.col("t10y2y").ewm_mean(span=5, ignore_nulls=True).alias("yc_slope_ema5"),
).with_columns(
    [
        (
            (pl.col("yc_slope_ema5") - pl.col("yc_slope_ema5").rolling_mean(250))
            / pl.col("yc_slope_ema5").rolling_std(250).clip(EPSILON, None)
        ).alias("yc_slope_zscore_250d"),
    ]
)
print("Yield-curve slope feature:")
macro_features.select(["timestamp", "t10y2y", "yc_slope_ema5", "yc_slope_zscore_250d"]).tail(5)

# %% [markdown]
# **结果解读**：Z-score 将曲线斜率相对于近期历史居中。
# 高于 +2 表示曲线异常陡峭，对应 risk-on 和增长预期；
# 低于 -2 表示曲线倒挂，是衰退信号。EMA 在不引入明显滞后的情况下去除日度噪声。

# %% [markdown]
# ## 2.5 风险 Regime 特征


# %%
def create_risk_regime_features(df: pl.DataFrame) -> pl.DataFrame:
    """创建风险 regime 指标。"""
    feature_exprs = []

    # VIX regime：<15 为低，15-25 为正常，>25 为高
    if "vixcls" in df.columns:
        feature_exprs.append(
            pl.when(pl.col("vixcls") < 15)
            .then(0)
            .when(pl.col("vixcls") < 25)
            .then(1)
            .otherwise(2)
            .alias("vix_regime")
        )
        # VIX 相对于 252 日最大值的比率
        feature_exprs.append(
            (pl.col("vixcls") / pl.col("vixcls").rolling_max(252).clip(EPSILON, None)).alias(
                "vix_relative_to_max"
            )
        )

    # 信用利差 regime
    if "credit_spread" in df.columns:
        feature_exprs.append(
            pl.when(pl.col("credit_spread") < 1.0)
            .then(0)
            .when(pl.col("credit_spread") < 2.0)
            .then(1)
            .otherwise(2)
            .alias("credit_regime")
        )

    return df.with_columns(feature_exprs) if feature_exprs else df


macro_features = create_risk_regime_features(macro_features)
print("Risk regime features:")
macro_features.select([c for c in macro_features.columns if "regime" in c or "relative" in c]).tail(
    5
)

# %% [markdown]
# ---
#
# # 第三部分：日历与季节性编码
#
# 日历特征编码**可预测时钟**：交易时段、星期、月份和计划事件。
# 核心原则是编码**阶段与临近程度**，而不是结果。

# %% [markdown]
# ## 3.1 周期编码
#
# 将月份编码为 1-12 的整数，会隐含 December > January 的顺序关系。
# 周期 sin/cos 编码可以消除这一伪关系：
#
# $$x_{\sin} = \sin\left(\frac{2\pi \cdot m}{12}\right), \quad x_{\cos} = \cos\left(\frac{2\pi \cdot m}{12}\right)$$

# %%
from ml4t.engineer.features.ml import cyclical_encode

from data import load_etfs

etfs = load_etfs()
spy = etfs.filter(pl.col("symbol") == "SPY").sort("timestamp")
calendar_start_dt = datetime.fromisoformat(CALENDAR_START_DATE)
spy = spy.filter(pl.col("timestamp") >= calendar_start_dt)

# 月份周期编码
month_encoded = cyclical_encode(pl.col("timestamp").dt.month(), period=12, name_prefix="month")
cal_df = spy.with_columns(**month_encoded)

# 星期编码：Monday=1，Friday=5
dow_encoded = cyclical_encode(pl.col("timestamp").dt.weekday(), period=5, name_prefix="dow")
cal_df = cal_df.with_columns(**dow_encoded)

print("Calendar encodings (last 10 rows):")
cal_df.select(["timestamp", "month_sin", "month_cos", "dow_sin", "dow_cos"]).tail(10)

# %% [markdown]
# **用途**：日历特征主要作为条件化使用的**状态变量**。
# 例如，动量信号在 1 月可能因 tax-loss selling reversal 而不同于其他月份。
# Time-to-event 编码，如距下次财报或 FOMC 的天数，也遵循同一模式。
#
# **注意**：vol ratio、percentile、decile 等波动率状态特征，以及 variance ratio、
# fractal efficiency 等价格派生 regime 指标，均来自价格数据，
# 因此在 `01_price_volume_features` 介绍。Signal × state interaction
# 和 feasibility overlay 见 `06_robustness_sensitivity`。

# %% [markdown]
# ## 3.2 Time-to-Event 编码
#
# Time-to-event 衡量距离已知未来事件的时间，如财报、FOMC、再平衡。
# 正文定义如下：
#
# $$d_{t,a} = \min(T_{\text{next}} - t, \; H_{\max})$$
#
# 其中 $T_{\text{next}}$ 是下一事件日期，$H_{\max}$ 为特征上限，
# 用于避免距事件很远时出现极端值。

# %%
# 合成财报日历仅供演示
# 实际系统应从 SEC EDGAR 申报日期加载
earnings_dates = []
for symbol in ["AAPL", "MSFT", "GOOGL"]:
    # 季度财报约在季末后 45 天公布
    for q_end in [
        date(2023, 3, 31),
        date(2023, 6, 30),
        date(2023, 9, 30),
        date(2023, 12, 31),
        date(2024, 3, 31),
        date(2024, 6, 30),
        date(2024, 9, 30),
        date(2024, 12, 31),
    ]:
        ann_date = q_end + timedelta(days=45)
        earnings_dates.append({"symbol": symbol, "earnings_date": ann_date})

earnings_cal = pl.DataFrame(earnings_dates).sort(["symbol", "earnings_date"])

# %%
# 创建日频日期并计算 time-to-event 特征
daily = (
    pl.DataFrame(
        {"timestamp": pl.date_range(date(2023, 1, 1), date(2024, 12, 31), "1d", eager=True)}
    )
    .filter(pl.col("timestamp").dt.weekday() < 5)
    .join(pl.DataFrame({"symbol": ["AAPL", "MSFT", "GOOGL"]}), how="cross")
    .sort(["symbol", "timestamp"])
)

# 向前滚动 join：为每个日期查找下一财报日期
H_MAX = 63  # 上限为 63 个交易日

daily_with_events = daily.join_asof(
    earnings_cal.sort(["symbol", "earnings_date"]),
    left_on="timestamp",
    right_on="earnings_date",
    by="symbol",
    strategy="forward",
).with_columns(
    [
        (pl.col("earnings_date") - pl.col("timestamp"))
        .dt.total_days()
        .clip(0, H_MAX)
        .alias("days_to_earnings"),
    ]
)

# %%
# 分箱为事件前后窗口
daily_with_events = daily_with_events.with_columns(
    pl.when(pl.col("days_to_earnings") <= 2)
    .then(pl.lit("pre_2d"))
    .when(pl.col("days_to_earnings") <= 5)
    .then(pl.lit("pre_5d"))
    .when(pl.col("days_to_earnings") > H_MAX - 1)
    .then(pl.lit("far"))
    .otherwise(pl.lit("normal"))
    .alias("event_proximity")
)

print("Time-to-event features:")
# 展示财报日期附近的样本
sample_symbol = "AAPL"
print(
    daily_with_events.filter(
        (pl.col("symbol") == sample_symbol)
        & (pl.col("timestamp").is_between(date(2023, 4, 25), date(2023, 5, 20)))
    ).select(["timestamp", "symbol", "days_to_earnings", "event_proximity"])
)

# %% [markdown]
# **结果解读**：Time-to-event 是**状态变量**，把交易日划分为离散临近窗口，
# 如 pre-2d、pre-5d、normal、far。这些窗口进入后续 signal × state interaction；
# IC 条件化模式见 `06_robustness_sensitivity`。本 notebook 只介绍编码步骤。

# %% [markdown]
# ## 总结
#
# ### 基本面
# - **价值**：账面市值比、盈利收益率、现金流收益率
# - **质量**：ROE、ROA、应计比率
# - **对齐**：两个数据框按 `[symbol, date]` 排序后执行 ASOF join
# - **脚手架**：市值近似只供教学
#
# ### 宏观
# - **Publication lag**：月频数据增加 30 天滞后
# - **前向填充**：计算同比/3 个月变化时使用填充后版本
# - **命名**：滚动中位数 $\neq$ 分位数排名，必须准确
# - **风险 regime**：根据 VIX 阈值和 spread 水平定义 credit regime
#
# ### 日历
# - **周期编码**：对月份、星期和 time-to-event 使用 sin/cos
# - **编码阶段，而不是结果**：编码时序，不编码事件后已实现变动
#
# ### 主要模式
#
# | 特征类型 | 更新频率 | 对齐方式 | 用途 |
# |--------------|-------------|-----------|----------|
# | 基本面 | 季频 | 按公告日期 ASOF | 因子信号 |
# | 宏观 | 日频/月频 | 前向填充 + 滞后 | 背景、regime |
# | 日历 | 确定性 | 直接编码 | 季节性 |
#
# ### 后续 Notebooks
#
# - `05_feature_selection`：特征选择与去重（第 8.6 节）
# - `06_robustness_sensitivity`：Regime 条件化与交互（第 8.6 节）
