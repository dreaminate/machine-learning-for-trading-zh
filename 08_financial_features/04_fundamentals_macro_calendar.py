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
# <a id="slow-features-and-context-fundamentals-macro-calendar"></a>
#
# # 慢变量特征与背景：基本面、宏观、日历
#
# **第 8 章：特征工程**
# **对应正文**：第 8.4 节 - 上下文与慢变量特征
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 notebook 介绍为更快信号提供背景的**慢变量特征**：
#
# 1. **基本面**：根据财务报表构建价值、质量、成长因子
# 2. **宏观**：经济指标、收益率曲线、信用利差与风险状态
# 3. **日历**：用于季节性形态的周期编码
#
# <a id="key-principle"></a>
#
# ## 核心原则
#
# 慢变量特征更新频率较低（按季度、月度或预定日程），但会影响日频决策。真正的约束是**数据完整性**：
# 确保每条观测只反映决策时点已知的信息。
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 所有示例均使用**真实数据**，包括 SEC XBRL 和 FRED 宏观数据。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Fama 和 French（1992、1993）：价值、规模、盈利能力因子
# - Cochrane（2011）：《Presidential Address: Discount Rates》，讨论因子动物园
# - Harvey、Liu 和 Zhu（2016）：《...and the Cross-Section of Expected Returns》
#
# <a id="case-study-mapping"></a>
#
# ## 案例研究映射
#
# | 案例研究 | 相关特征 |
# |------------|-------------------|
# | ETF（`etfs`） | 日历编码、宏观市场状态 |
# | 美国公司特征（`us_firm_characteristics`） | 全部基本面因子 |
# | S&P 500 股票与期权（`sp500_equity_option_analytics`） | 宏观数据与 VIX 市场状态 |

# %%
"""慢变量特征与背景：为更快信号提供条件信息的基本面、宏观与日历特征。"""

from __future__ import annotations

import logging
import warnings
from datetime import date, datetime, time, timedelta

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_macro as _load_macro_canonical
from data import load_sec_xbrl_fundamentals

# 导入 utils.style 会注册并启用 ML4T Plotly 模板。
from utils.style import COLORS, show_plotly_with_alt

# join_asof 指定 `by` 后，polars 无法验证每组是否已排序，因此每次调用都会发出警告；下方两处调用传入的数据框
# 都按 [symbol, join-key] 排序，满足 join 要求。对该警告单独命名过滤，可让其他 polars 警告继续显示。
warnings.filterwarnings(
    "ignore",
    message="Sortedness of columns cannot be checked when 'by' groups provided",
    category=UserWarning,
)

# %% tags=["parameters"]
SEED = 42
CALENDAR_START_DATE = "2015-01-01"

# %% [markdown]
# ---
#
# <a id="part-1-fundamental-factors"></a>
#
# # 第一部分：基本面因子
#
# 基本面因子按季度更新，但会影响日频交易决策。
#
# **主要难点**：
# - 时点正确性：使用公告日期，而不是报告期末日期
# - 前向填充到日频
# - 两次公告之间的因子陈旧性

# %% [markdown]
# <a id="load-fundamental-data"></a>
#
# ## 加载基本面数据
#
# <a id="scope-scaffolding-for-the-construction-mechanics-not-a-real-data-value-pipeline"></a>
#
# ### 范围：仅演示构造机制，不是基于真实数据的价值因子流水线
#
# `load_fundamentals()` 读取 SEC XBRL 文件。XBRL 提供会计数据
#（账面权益、盈利、经营现金流、资本支出），但**不**提供市值；市值需要根据公告日的市场价格计算。
# 为了让下方价值因子单元格仅凭 XBRL 输出也能运行，本 notebook 使用 `market_cap = 2 × book_value` 作为近似。
# 这是一个**脚手架**值，可让后续的 `compute_value_factors()` 单元格展示账面市值比、盈利收益率和现金流收益率的
# 计算过程，但计算出的数值**不是真实数据因子值**。
#
# 无前视偏差的真实数据版本会在公告日将 XBRL 基本面与日频调整后价格合并，并遵守时点要求；
# 这一实现见 `us_firm_characteristics` 案例研究，并使用 `data/equities/loader.py` 中的
# `load_firm_characteristics()` 加载器。生产版本见第 11 章案例流水线
#（`case_studies/us_firm_characteristics/`）以及 Chen-Pelger-Zhu（2020）面板。

# %%
# 分母安全常数，供全部因子计算使用
EPSILON = 1e-10


# %% [markdown]
# XBRL 加载器会为每个 us-gaap 概念提供一列，并将列名转为小写。下方的映射表为这些列指定了更短的名称，
# 供本 notebook 其余部分使用。

# %%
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

    注意：由于 XBRL 不发布市值，`market_cap` 仍使用 2×账面价值的脚手架近似。
    生产系统应在公告日与实际价格数据合并。
    """
    df = load_sec_xbrl_fundamentals().rename(_XBRL_RENAMES)

    # `assets` 保留小写概念名；为后续代码添加别名
    df = df.with_columns(
        [
            # 市值近似，仅作脚手架：XBRL 不包含市值
            (pl.col("book_value") * 2.0).alias("market_cap"),
            pl.col("assets").alias("total_assets"),
        ]
    )

    # 应计项：盈利 - 经营现金流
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
# <a id="value-factors"></a>
#
# ## 价值因子
#
# 价值因子用于识别相对于基本面折价交易的股票。
#
# > **提醒**：以下每个因子的分母都包含 `market_cap`，而该 `market_cap` 字段使用第 1.1 节所述的
# > `2 × book_value` 脚手架值。本单元只演示账面市值比、盈利收益率和现金流收益率的*构造过程*；
# > 得到的*数值*不是真实数据因子值。生产版本见 `us_firm_characteristics` 案例。


# %%
def compute_value_factors(df: pl.DataFrame) -> pl.DataFrame:
    """
    计算价值因子，并截断分母以保证数值安全。
    """
    return df.with_columns(
        [
            # 账面市值比
            (pl.col("book_value") / pl.col("market_cap").clip(EPSILON, None)).alias(
                "book_to_market"
            ),
            # 盈利收益率
            (pl.col("earnings") / pl.col("market_cap").clip(EPSILON, None)).alias("earnings_yield"),
            # 现金流收益率
            (pl.col("operating_cf") / pl.col("market_cap").clip(EPSILON, None)).alias("cf_yield"),
            # 自由现金流收益率
            (
                (pl.col("operating_cf") - pl.col("capex"))
                / pl.col("market_cap").clip(EPSILON, None)
            ).alias("fcf_yield"),
        ]
    )


value_df = compute_value_factors(fundamentals)
print("Value factors computed:")
print(value_df.select(["symbol", "fiscal_quarter_end", "book_to_market", "earnings_yield"]).tail(5))

# 账面市值比被脚手架固定住，并非实际测得。应展示这一点，而不是将其作为结论；这样读者换入真实市值后，
# 就能看到该结论如何变化。
_btm = value_df["book_to_market"].drop_nulls()
print()
print(f"book_to_market takes {_btm.n_unique()} distinct value(s) across {len(_btm)} rows")
print(f"  min {_btm.min():.6f}, max {_btm.max():.6f}")
print(f"earnings_yield takes {value_df['earnings_yield'].drop_nulls().n_unique()} distinct values")

# %% [markdown]
# **解读**：解读这些比率前，先查看上方打印的不同取值数量。账面市值比在所有行中都只有一个取值，因为该脚手架按
# 固定倍数从 `book_value` 推算 `market_cap`，而不是读取市场价格。本单元展示公式，但没有展示横截面；常量列无法用于排名。
#
# 在真实数据中，该比率会变化；较低的账面市值比表示市场给公司的定价远高于其账面价值，通常被解读为无形资产或
# 预期增长带来的溢价。盈利收益率是盈利除以市值，也就是市盈率的倒数，因此数值越高越偏向价值。此处盈利收益率
# 确实会变化，因为盈利随季度变化，而账面市值比被固定住；这也是它的不同取值数量较大的原因。

# %% [markdown]
# <a id="quality-factors"></a>
#
# ## 质量因子
#
# 质量因子用于识别财务状况稳健的公司。


# %%
def compute_quality_factors(df: pl.DataFrame) -> pl.DataFrame:
    """
    在保证分母安全的前提下计算质量因子。
    """
    return df.with_columns(
        [
            # ROE
            (pl.col("earnings") / pl.col("book_value").clip(EPSILON, None)).alias("roe"),
            # ROA
            (pl.col("earnings") / pl.col("total_assets").clip(EPSILON, None)).alias("roa"),
            # 应计比率；越低表示质量越好
            (pl.col("accruals") / pl.col("total_assets").clip(EPSILON, None)).alias(
                "accruals_ratio"
            ),
            # 杠杆率
            (pl.col("total_debt") / pl.col("total_assets").clip(EPSILON, None)).alias(
                "debt_to_assets"
            ),
        ]
    )


quality_df = compute_quality_factors(value_df)
print("Quality factors computed:")
quality_df.select(["symbol", "fiscal_quarter_end", "roe", "roa", "accruals_ratio"]).tail(10)

# %% [markdown]
# <a id="daily-alignment-with-correct-asof-join"></a>
#
# ## 使用正确的 ASOF join 进行日频对齐
#
# **关键**：两个 DataFrame 都必须按连接键排序。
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

    注意：两个数据框都必须按连接键排序。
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
    # Polars 的 weekday()：周一=1，周日=7，因此 <=5 会保留周一至周五（工作日）。
    .filter(pl.col("timestamp").dt.weekday() <= 5)
    .join(pl.DataFrame({"symbol": symbols}), how="cross")
)

aligned = align_factors_to_daily(
    quality_df.select(
        ["symbol", "announcement_date", "fiscal_quarter_end", "roe", "book_to_market"]
    ),
    daily_dates,
)

print(f"Daily aligned: {len(aligned):,} rows across {aligned['symbol'].n_unique()} symbols")

# %% [markdown]
# ASOF join 将时点纪律直观地呈现出来：日频 ROE 呈阶梯状，**仅**在公告日变化，并将最近一次报告的数值保持到下一次
# 申报。绘制单个标的后可看到阶梯；琥珀色虚线标出每个阶梯对应的季度公告日期。

# %% [markdown]
# `unique()` 不保证顺序稳定；由于部分标的缺少 XBRL 盈利数据，它们在此切片中的 ROE 全为 null。
# 因此下方采用确定性的选择方式：选取日频 ROE 缺失最少的标的，使图中的阶梯线保持连续。

# %%
viz_symbol = (
    aligned.group_by("symbol")
    .agg(pl.col("roe").is_not_null().sum().alias("n_obs"))
    .sort(["n_obs", "symbol"], descending=[True, False])["symbol"][0]
)
viz_aligned = aligned.filter(pl.col("symbol") == viz_symbol).sort("timestamp")
ann_dates = (
    quality_df.filter(pl.col("symbol") == viz_symbol)
    .select("announcement_date")
    .drop_nulls()
    .unique()
    .sort("announcement_date")["announcement_date"]
    .to_list()
)

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=viz_aligned["timestamp"].to_list(),
        y=viz_aligned["roe"].to_list(),
        mode="lines",
        line=dict(color=COLORS["blue"], shape="hv"),  # 阶梯后延：向前保持该数值
        name="Daily ROE (ASOF backward-fill)",
    )
)
for ad in ann_dates:
    if date(2024, 1, 1) <= ad <= date(2024, 12, 31):
        fig.add_vline(x=ad, line_dash="dash", line_color=COLORS["amber"])

# 根据已绘制数值并留出边距来固定纵轴范围，使幅度较小的季度阶梯铺满坐标轴，
# 而不是被自动缩放压扁。
lo, hi = viz_aligned["roe"].min(), viz_aligned["roe"].max()
pad = (hi - lo) * 0.25
fig.update_layout(
    height=420,
    title=f"Between filings ROE steps only on announcement dates ({viz_symbol})",
    showlegend=False,
)
fig.update_xaxes(title_text="Trading day (2024)")
fig.update_yaxes(
    title_text="Return on equity (earnings / book value)",
    range=[lo - pad, hi + pad],
)
show_plotly_with_alt(
    fig,
    (
        "A step chart of return on equity for one company across 2024, drawn as a dark "
        "line against a vertical axis labelled earnings over book value. The line holds "
        "perfectly flat between filings and changes level only where a dashed amber "
        "vertical line marks an announcement date; three such lines sit in early May, "
        "early August and early November. The first announcement steps the level down, "
        "the second steps it up past where it began, and the third steps it up again to "
        "the highest level of the year, which then holds to the right edge."
    ),
)

# %% [markdown]
# <a id="inflated-sample-size-warning"></a>
#
# ### 样本量膨胀警告
#
# 将季度数据前向填充到日频会夸大表面上的样本量。每条基本面观测都会重复出现在下一次公告前的每个交易日，
# 大约覆盖一个季度，因此日频面板会多次重复同一份信息。下方单元格报告本示例中的实际膨胀倍数。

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
        f"\nEach fundamental observation is repeated ~{inflation_ratio:.0f} times via forward-fill."
        "\nThis inflates t-statistics if not accounted for."
        "\nSee Section 7.2 on uniqueness weighting for the correction."
    )

# %% [markdown]
# ---
#
# <a id="part-2-macro-features"></a>
#
# # 第二部分：宏观特征
#
# 宏观数据包含日频、周频、月频与季频等混合频率。
#
# **主要考虑因素**：
# - **发布时间滞后**：月频数据通常延迟 2-4 周发布
# - **数据修订**：初值经常被修订
# - **谨慎前向填充**：设置期限，避免使用过度陈旧的数据

# %% [markdown]
# <a id="load-macro-data"></a>
#
# ## 加载宏观数据
#
# > **发布时间滞后提示**：宏观数据存在明显发布延迟。
# > 保守做法是将月频数据至少滞后 30 天。


# %%
macro = _load_macro_canonical()
print(f"Macro data: {len(macro):,} rows")
print(f"Columns: {[c for c in macro.columns if c != 'timestamp'][:10]}")

# %% [markdown]
# <a id="trend-features-with-publication-lag"></a>
#
# ## 带发布时间滞后的趋势特征
#
# > **保守滞后**：月频数据增加 30 天滞后，以确保数据在相应交易日确实已经可得。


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
# **解读**：宏观数据的 Z-score 衡量当前指标水平相对于近期历史是否异常。VIX 的 Z-score 为 +2，表示
# 恐慌程度高于过去 21 日或 63 日的水平，这会影响动量和 carry 信号的表现。

# %% [markdown]
# <a id="monthly-features-with-correct-forward-fill"></a>
#
# ## 正确前向填充的月频特征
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
# <a id="relative-value-features"></a>
#
# ## 相对价值特征
#
# **命名要求**：滚动中位数不等于分位数排名，必须准确区分。


# %%
def create_relative_value_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    使用准确命名创建相对价值特征。

    注意：rolling_median 不是分位数排名，而是中位数。
    分位数排名应为 `rank(current) / count`，使用 0-100 标度。
    """
    feature_exprs = []

    # 信用利差，如数据可用
    if "bamlc0a0cm" in df.columns:
        feature_exprs.append(pl.col("bamlc0a0cm").alias("credit_spread"))

    # 期限利差，如数据可用
    if "t10y2y" in df.columns:
        feature_exprs.append(pl.col("t10y2y").alias("term_spread"))

    if feature_exprs:
        df = df.with_columns(feature_exprs)

    # 滚动中位数；不是百分位排名，命名必须准确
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
# <a id="yield-curve-slope-feature"></a>
#
# ## 收益率曲线斜率特征
#
# 收益率曲线斜率是 10 年期减去 2 年期的利差，数据字段为 `t10y2y`。下方会进行两种变换，窗口长度在下一单元格
# 以常量声明：使用指数移动平均平滑日频序列，再计算滚动 Z-score，使当前水平相对于自身近期区间解读，
# 而不是依据绝对基点数解读。
#
# 两个窗口都按**日历日**计数；从基于价格 bar 的 notebook 复制窗口长度前，必须先确认这一点。由于 FRED 序列会前向填充
# 到日频网格，这个宏观面板为每个日期都保留一行，包括周末和节假日。在价格 bar 上，250 行代表一个交易年；
# 在这里，同样的 250 行只覆盖约八个月。下方单元格会断言网格间隔，而不是依赖假设。

# %%
# 上述窗口长度按日历日命名，因为宏观面板使用日历日网格。
YC_EMA_SPAN_DAYS = 7  # 对日频利差做一周平滑
YC_ZSCORE_WINDOW_DAYS = 365  # 计算相对于市场状态的一年滚动 Z-score

_gaps = macro_features["timestamp"].sort().diff().drop_nulls().dt.total_days().unique().to_list()
print(f"spacing between macro rows, in days: {sorted(_gaps)}")
if sorted(_gaps) != [1]:
    raise ValueError(
        "the macro panel is not on a one-calendar-day grid, so the window constants above "
        f"do not mean what they say; observed gaps: {sorted(_gaps)}"
    )

macro_features = macro_features.with_columns(
    pl.col("t10y2y").ewm_mean(span=YC_EMA_SPAN_DAYS, ignore_nulls=True).alias("yc_slope_ema"),
).with_columns(
    [
        (
            (pl.col("yc_slope_ema") - pl.col("yc_slope_ema").rolling_mean(YC_ZSCORE_WINDOW_DAYS))
            / pl.col("yc_slope_ema").rolling_std(YC_ZSCORE_WINDOW_DAYS).clip(EPSILON, None)
        ).alias("yc_slope_zscore"),
    ]
)
# %% [markdown]
# 下方两个面板展示完整历史。上方面板画出原始的 10 年期减 2 年期利差及其平滑值；阴影区域标出利差低于零的倒挂，
# 这是典型的衰退先行指标。下方面板显示 Z-score，它将同一斜率相对于近期市场状态重新表达；因此，读数远离零表示
# 曲线在当前时期异常，而不只是其绝对水平异常。
#
# 图表打印的阴影倒挂区间计数中包含若干仅持续一天的事件。它们仍会绘制出来，但在当前宽度下不足一个像素：
# 25 年跨度对应 900 像素，每一天约占 0.1 个像素。应查看计数，而不要试图在图上找出这些区间。持续一天的倒挂
# 是序列中的事实，但该跨度的图无法显示；因此应将计数放在图旁，而不是重新绘制图表。

# %%
yc = macro_features.select(["timestamp", "t10y2y", "yc_slope_ema", "yc_slope_zscore"]).drop_nulls(
    "yc_slope_zscore"
)

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=[
        f"10Y-2Y spread and its {YC_EMA_SPAN_DAYS}-calendar-day EMA",
        f"{YC_ZSCORE_WINDOW_DAYS}-calendar-day z-score of the EMA slope",
    ],
)
fig.add_trace(
    go.Scatter(
        x=yc["timestamp"].to_list(),
        y=yc["t10y2y"].to_list(),
        name="Raw spread",
        line=dict(color=COLORS["neutral"], width=1),
        opacity=0.5,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=yc["timestamp"].to_list(),
        y=yc["yc_slope_ema"].to_list(),
        name=f"{YC_EMA_SPAN_DAYS}-day EMA",
        line=dict(color=COLORS["blue"], width=2),
    ),
    row=1,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["copper"], row=1, col=1)

# 为每次倒挂区间着色，即利差低于零的连续日期段。通过标记符号变化并按编号分组来确定区间；
# 因此，中间仅隔一天正值的两段倒挂仍会分开，而不会合并。
_inv = yc.with_columns((pl.col("t10y2y") < 0).alias("inverted")).with_columns(
    (pl.col("inverted") != pl.col("inverted").shift(1)).fill_null(True).cum_sum().alias("episode")
)
# 左右各留半天边距，使只有一天的区间也能显示为可见色带，而不是宽度为零、完全不绘制的矩形。
# 先将端点转换为 datetime：它们原本是 pl.Date，日期运算只保留 timedelta 的整天部分。
_pad = timedelta(hours=12)
_episodes = (
    _inv.filter("inverted")
    .group_by("episode")
    .agg([pl.col("timestamp").min().alias("start"), pl.col("timestamp").max().alias("end")])
    .sort("start")
    .iter_rows(named=True)
)
_single_day = 0
for _ep in _episodes:
    _x0 = datetime.combine(_ep["start"], time.min) - _pad
    _x1 = datetime.combine(_ep["end"], time.min) + _pad
    if _x0 >= _x1:
        raise ValueError(f"inversion band {_ep['start']}..{_ep['end']} has no width to draw")
    _single_day += _ep["start"] == _ep["end"]
    fig.add_vrect(
        x0=_x0,
        x1=_x1,
        fillcolor=COLORS["copper"],
        opacity=0.12,
        line_width=0,
        row=1,
        col=1,
    )
print(f"shaded inversion episodes, of which single-day: {_single_day}")

fig.add_trace(
    go.Scatter(
        x=yc["timestamp"].to_list(),
        y=yc["yc_slope_zscore"].to_list(),
        name="z-score",
        line=dict(color=COLORS["blue"], width=1.5),
    ),
    row=2,
    col=1,
)
fig.add_hline(y=2, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
fig.add_hline(y=-2, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
fig.update_layout(
    height=560,
    title="The yield-curve slope, EMA-smoothed and restated as a z-score",
    showlegend=False,
)
fig.update_yaxes(title_text="Spread (pct points)", row=1, col=1)
fig.update_yaxes(title_text="z-score (std devs)", row=2, col=1)
fig.update_xaxes(title_text="Date", row=2, col=1)
show_plotly_with_alt(
    fig,
    (
        "Two stacked panels sharing a date axis running from the early 2000s to the "
        "mid-2020s. The top panel plots the ten-year minus two-year Treasury spread in "
        "percentage points, a faint grey raw series under a darker smoothed line, "
        "against a dashed zero line. The spread rises to a broad peak in the early "
        "2000s, falls to around zero by the middle of that decade, peaks again around "
        "2010, then declines in steps to sit below zero for the last stretch before "
        "recovering at the right edge. Pale copper vertical bands shade the periods "
        "where the spread is below zero: two narrow bands close together in the middle "
        "2000s, and one wide band covering most of the final years. The bottom panel "
        "plots the same slope as a rolling z-score in standard deviations, which swings "
        "much faster than the level above it and crosses outside the dashed reference "
        "lines at plus and minus two repeatedly across the span."
    ),
)

# %% [markdown]
# **结果解读**：Z-score 将曲线斜率相对于近期历史居中。
# 高于 +2 表示曲线异常陡峭，对应风险偏好上升和增长预期；
# 低于 -2 表示曲线倒挂，是衰退信号。EMA 在不引入明显滞后的情况下去除日度噪声。

# %% [markdown]
# <a id="risk-regime-features"></a>
#
# ## 风险市场状态特征


# %%
def create_risk_regime_features(df: pl.DataFrame) -> pl.DataFrame:
    """创建风险市场状态指标。"""
    feature_exprs = []

    # VIX 市场状态：<15 为低，15-25 为正常，>25 为高
    if "vixcls" in df.columns:
        feature_exprs.append(
            pl.when(pl.col("vixcls") < 15)
            .then(0)
            .when(pl.col("vixcls") < 25)
            .then(1)
            .otherwise(2)
            .alias("vix_regime")
        )
    # VIX 相对于过去 252 日最大值的比率
        feature_exprs.append(
            (pl.col("vixcls") / pl.col("vixcls").rolling_max(252).clip(EPSILON, None)).alias(
                "vix_relative_to_max"
            )
        )

    # 信用利差市场状态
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
# <a id="part-3-calendar-and-seasonal-encodings"></a>
#
# # 第三部分：日历与季节性编码
#
# 日历特征编码**可预测时钟**：交易时段、星期、月份和计划事件。
# 核心原则是编码**阶段与临近程度**，而不是结果。

# %% [markdown]
# <a id="cyclical-encoding"></a>
#
# ## 周期性编码
#
# 将月份编码为 1-12 的整数，会隐含十二月大于一月的顺序关系。
# 周期性 sin/cos 编码可以消除这一伪关系：
#
# $$x_{\sin} = \sin\left(\frac{2\pi \cdot m}{12}\right), \quad x_{\cos} = \cos\left(\frac{2\pi \cdot m}{12}\right)$$

# %%
from ml4t.engineer.features.ml import cyclical_encode

from data import load_etfs

etfs = load_etfs()
spy = etfs.filter(pl.col("symbol") == "SPY").sort("timestamp")
calendar_start_dt = datetime.fromisoformat(CALENDAR_START_DATE)
spy = spy.filter(pl.col("timestamp") >= calendar_start_dt)

# cyclical_encode 每次调用都会将自身 logger 级别重置为 INFO，因此使用全局 disable 开关（而非 setLevel）
# 才能可靠地阻止每次调用输出的
# "Starting/Completed calculation" 日志显示给读者。
logging.disable(logging.INFO)
# 月份的周期编码
month_encoded = cyclical_encode(pl.col("timestamp").dt.month(), period=12, name_prefix="month")
cal_df = spy.with_columns(**month_encoded)

# 星期编码：周一=1，周五=5
dow_encoded = cyclical_encode(pl.col("timestamp").dt.weekday(), period=5, name_prefix="dow")
cal_df = cal_df.with_columns(**dow_encoded)
logging.disable(logging.NOTSET)

print(f"Calendar encodings added to {len(cal_df):,} SPY daily rows (month_sin/cos, dow_sin/cos)")

# %% [markdown]
# 在单位圆上最容易看出这种编码的作用。将每个月映射到 $(\cos\theta, \sin\theta)$，十二个月便均匀分布在圆周上，
# 十二月（12）会紧邻一月（1），形成整数 1-12 编码所破坏的“首尾相接”关系。圆周上的距离对应日历上的距离。

# %%
# 提取上方实际生成的 12 种不同月份编码。
month_circle = (
    cal_df.select(
        month=pl.col("timestamp").dt.month(),
        month_sin="month_sin",
        month_cos="month_cos",
    )
    .unique()
    .sort("month")
)
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# 重复第一个点闭合圆环，使连线首尾相接。
xs = month_circle["month_cos"].to_list()
ys = month_circle["month_sin"].to_list()
labels = [month_names[m - 1] for m in month_circle["month"].to_list()]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=xs + xs[:1],
        y=ys + ys[:1],
        mode="lines",
        line=dict(color=COLORS["slate"], width=1, dash="dot"),
        showlegend=False,
    )
)
fig.add_trace(
    go.Scatter(
        x=xs,
        y=ys,
        mode="markers+text",
        marker=dict(color=COLORS["blue"], size=11),
        text=labels,
        textposition="top center",
        showlegend=False,
    )
)
fig.update_layout(
    height=520,
    title="Cyclical encoding places December and January adjacent on the unit circle",
)
fig.update_xaxes(title_text="month_cos", range=[-1.6, 1.6], zeroline=True)
fig.update_yaxes(title_text="month_sin", range=[-1.6, 1.6], zeroline=True, scaleanchor="x")
show_plotly_with_alt(
    fig,
    (
        "A scatter of twelve points arranged evenly around a circle of radius one, "
        "centred on the origin, with faint horizontal and vertical axis lines through "
        "the centre and a dashed line joining consecutive points. The horizontal axis "
        "is labelled month_cos and the vertical month_sin. Each point carries a month "
        "abbreviation: March sits at the top, June at the left, September at the "
        "bottom and December at the right, with the remaining months spaced between "
        "them in calendar order. December and January sit side by side on the ring, "
        "separated by the same gap as any other consecutive pair."
    ),
)

# %% [markdown]
# **用途**：日历特征主要作为条件化使用的**状态变量**。
# 例如，受税损卖出后的反转影响，动量信号在 1 月可能不同于其他月份。
# 距事件时间编码（如距离下一次财报或 FOMC 的天数）也遵循同一模式。
#
# **注意**：vol ratio、percentile、decile 等波动率状态特征，以及 Variance Ratio、
# Fractal Efficiency 等价格派生市场状态指标，均源自价格数据，
# 因此在 `01_price_volume_features` 中介绍。信号×状态交互
# 和可行性叠加层见 `06_robustness_sensitivity`。

# %% [markdown]
# <a id="time-to-event-encoding"></a>
#
# ## 距事件时间编码
#
# 距事件时间衡量接近已知未来事件的程度，例如财报、FOMC 或再平衡日期。
# 正文定义如下：
#
# $$d_{t,a} = \min(T_{\text{next}} - t, \; H_{\max})$$
#
# 其中 $T_{\text{next}}$ 是下一事件日期，$H_{\max}$ 是该特征的上限，
# 用于避免距离事件较远时出现极端值。

# %% [markdown]
# 下方的财报日历是合成的：每个季度末之后都固定若干天安排一次财报。真实系统会从 SEC EDGAR 读取申报日期；
# 这里关注的是编码方式，而不是日期。

# %%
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
# 创建日频日期并计算距事件时间特征
daily = (
    pl.DataFrame(
        {"timestamp": pl.date_range(date(2023, 1, 1), date(2024, 12, 31), "1d", eager=True)}
    )
    # Polars 的 weekday()：周一=1，周日=7，因此 <=5 会保留周一至周五（工作日）。
    .filter(pl.col("timestamp").dt.weekday() <= 5)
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

n_dates = daily_with_events["timestamp"].n_unique()
print(f"Time-to-event features computed for 3 symbols across {n_dates} trading days")

# %% [markdown]
# 该特征呈锯齿状：随着财报日期临近，数值逐渐降至零；次日重置为 `H_MAX` 上限（此时距离下一事件超过 63 天，
# 图中以铜色虚线表示），随后再逐渐倒数至下一季度公告。图表展示了一个标的两年间的情况。

# %%
saw = daily_with_events.filter(pl.col("symbol") == "AAPL").sort("timestamp")

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=saw["timestamp"].to_list(),
        y=saw["days_to_earnings"].to_list(),
        mode="lines",
        line=dict(color=COLORS["blue"], width=1.5),
        name="Days to earnings",
    )
)
fig.add_hline(y=H_MAX, line_dash="dash", line_color=COLORS["copper"])
fig.update_layout(
    height=420,
    title="Days-to-earnings counts down to zero at each announcement, then resets",
    showlegend=False,
)
fig.update_xaxes(title_text="Date")
fig.update_yaxes(title_text="Trading days to next earnings (capped at H_max)")
show_plotly_with_alt(
    fig,
    (
        "A sawtooth line chart across roughly two years, with the vertical axis giving "
        "trading days to the next earnings announcement and a dashed amber horizontal "
        "line marking the cap near the top of the axis. The series rides flat along "
        "that cap, then falls in a straight diagonal to zero at each announcement, "
        "where it jumps vertically back to the cap and begins again. Eight such "
        "descents appear, spaced about a quarter apart, and the final one is still "
        "part-way down at the right edge."
    ),
)

# %% [markdown]
# **解读**：距事件时间是一个**状态变量**，用于将交易日划分为离事件远近不同的窗口
#（pre-2d、pre-5d、normal、far）。这些窗口可用于下游的信号×状态交互
#（IC 条件化方法见 `06_robustness_sensitivity`）；本 notebook 只介绍编码步骤。

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# <a id="fundamentals"></a>
#
# ### 基本面
# - **价值**：账面市值比、盈利收益率、现金流收益率
# - **质量**：ROE、ROA、应计比率
# - **对齐**：两个数据框按 `[symbol, date]` 排序后执行 ASOF join
# - **脚手架**：市值近似只供教学
#
# <a id="macro"></a>
#
# ### 宏观
# - **发布时间滞后**：月频数据增加 30 天滞后
# - **前向填充**：计算同比/3 个月变化时使用填充后版本
# - **命名**：滚动中位数 $\neq$ 分位数排名，必须准确
# - **风险状态**：根据 VIX 阈值和利差水平识别信用状态
#
# <a id="calendar"></a>
#
# ### 日历
# - **周期编码**：对月份、星期和距事件时间使用 sin/cos
# - **编码阶段，而不是结果**：编码时点，不编码事件后已实现的变动
#
# <a id="key-patterns"></a>
#
# ### 主要模式
#
# | 特征类型 | 更新频率 | 对齐方式 | 用途 |
# |--------------|-------------|-----------|----------|
# | 基本面 | 季频 | 按公告日期执行 ASOF join | 因子信号 |
# | 宏观 | 日频/月频 | 前向填充 + 滞后 | 背景、市场状态 |
# | 日历 | 确定性 | 直接编码 | 季节性 |
#
# <a id="next-notebooks"></a>
#
# ### 后续 notebook
#
# - `05_feature_selection`：特征筛选与去重（§8.6）
# - `06_robustness_sensitivity`：市场状态条件化与交互（§8.6）
