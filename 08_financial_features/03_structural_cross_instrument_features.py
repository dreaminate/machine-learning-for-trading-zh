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
# # 结构性与跨工具特征
#
# **第 8 章：特征工程**
# **对应正文**：第 8.3 节 - 结构性与跨工具特征
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 本 notebook 演示需要**单一资产价格序列之外的数据**才能构建的特征，
# 包括期限结构、跨工具关系与衍生品隐含量。这些特征编码的信息
# 无法从任何单独的价格历史中观察到。
#
# ## 学习目标
#
# 1. 根据期货期限结构数据计算 carry（roll yield）
# 2. 构建跨资产 beta 与 lead-lag 相关特征
# 3. 提取 options-implied 特征：ATM IV、risk reversal、IV 期限结构、VRP
# 4. 理解期权特征对波动率曲面稳定性的要求
#
# ## 本 Notebook 涵盖的特征家族
#
# | 家族 | 代表性特征 | 数据源 |
# |--------|------------------------|-------------|
# | **Carry 与期限结构** | Roll yield、曲线斜率/曲率 | CME futures |
# | **跨资产结构** | Rolling beta、lead-lag、relative value | ETF |
# | **Options-Implied** | ATM IV、risk reversal、VRP、term slope | S&P 500 options |
#
# ## 数据使用原则
#
# 所有示例均使用**真实数据**：CME futures、ETF 和 S&P 500 options。

# %%
"""结构性与跨工具特征：carry、跨资产与 options-implied 特征家族。"""

from __future__ import annotations

import warnings
from datetime import datetime
from typing import cast

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils.paths import get_chapter_dir

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
SEED = 42
FUTURES_START_DATE = ""
ETF_START_DATE = ""
OPT_SYMBOLS = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "BA", "XOM", "KO"]
OPTIONS_START_DATE = "2019-01-01"


# %%
def ensure_df(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """将 loader 输出统一转换为 notebook 使用的 eager DataFrame。"""
    return cast(pl.DataFrame, df.collect() if isinstance(df, pl.LazyFrame) else df)


# %% [markdown]
# ---
#
# # 第一部分：Carry 与期限结构
#
# Carry 特征编码**风险补偿**：在价格不变的情况下，持有头寸获得的收益。
# 期货 roll yield 是典型示例。
#
# 核心公式：
#
# $$\text{carry}_{t,c} = \frac{F_{t,c}^{\text{near}} - F_{t,c}^{\text{far}}}{F_{t,c}^{\text{near}}} \times \frac{365}{\Delta T}$$
#
# - 正 carry（backwardation）：近月 > 远月，持有可获得收益
# - 负 carry（contango）：近月 < 远月，持有需要付出成本

# %% [markdown]
# ## 1.1 加载期货数据

# %%
from data import load_cme_futures

# 选择横跨不同资产类别的 4 个高流动性品种
PRODUCTS = ["ES", "CL", "GC", "ZN"]

futures = ensure_df(load_cme_futures(products=PRODUCTS, tenors=[0, 1, 2]))

if FUTURES_START_DATE:
    futures = futures.filter(
        pl.col("session_date") >= datetime.strptime(FUTURES_START_DATE, "%Y-%m-%d")
    )

print(f"Futures: {len(futures):,} rows")
print(f"Products: {futures['product'].unique().to_list()}")
print(f"Tenors: {futures['tenor'].unique().sort().to_list()}")
print(f"Date range: {futures['session_date'].min()} to {futures['session_date'].max()}")

# %% [markdown]
# ## 1.2 Roll Yield（手工实现）
#
# Roll yield 是近月与远月合约价差的年化值。
# 这里对 tenor 执行 pivot 后计算 spread。


# %%
def compute_roll_yield(df: pl.DataFrame) -> pl.DataFrame:
    """
    根据 tenor 0（近月）和 tenor 1（次近月）计算年化 roll yield。

    Roll yield = (F_near - F_far) / F_near * (365 / DeltaT)

    使用典型月度换月周期，近似取 DeltaT ≈ 30 天。
    """
    # 对 tenor 执行 pivot，使近月和次近月价格并列
    front = df.filter(pl.col("tenor") == 0).select(
        ["session_date", "product", pl.col("close").alias("close_front")]
    )
    deferred = df.filter(pl.col("tenor") == 1).select(
        ["session_date", "product", pl.col("close").alias("close_deferred")]
    )

    # 合并并计算 carry
    carry = front.join(deferred, on=["session_date", "product"], how="inner")
    carry = carry.with_columns(
        [
            # 原始 roll yield
            ((pl.col("close_front") - pl.col("close_deferred")) / pl.col("close_front")).alias(
                "roll_yield_raw"
            ),
            # 年化；假设换月周期约 30 天
            (
                (pl.col("close_front") - pl.col("close_deferred"))
                / pl.col("close_front")
                * (365 / 30)
            ).alias("roll_yield_ann"),
        ]
    )

    return carry.sort(["product", "session_date"])


carry_df = compute_roll_yield(futures)

print("Roll yield (last rows per product):")
for product in PRODUCTS:
    row = carry_df.filter(pl.col("product") == product).tail(1)
    if len(row) > 0:
        ry = row["roll_yield_ann"][0]
        print(f"  {product}: {ry:+.4f} ({'backwardation' if ry > 0 else 'contango'})")

# %% [markdown]
# ## 1.3 期限结构斜率与曲率
#
# 使用三个 tenor 还可以提取斜率与曲率：
#
# - **Slope**：$(F_0 - F_2) / F_0$，表示期限结构整体方向
# - **Curvature**：$F_0 - 2 \cdot F_1 + F_2$，表示 butterfly 形态


# %%
def compute_term_structure_features(df: pl.DataFrame) -> pl.DataFrame:
    """根据三 tenor 期限结构计算斜率和曲率。"""
    t0 = df.filter(pl.col("tenor") == 0).select(
        ["session_date", "product", pl.col("close").alias("c0")]
    )
    t1 = df.filter(pl.col("tenor") == 1).select(
        ["session_date", "product", pl.col("close").alias("c1")]
    )
    t2 = df.filter(pl.col("tenor") == 2).select(
        ["session_date", "product", pl.col("close").alias("c2")]
    )

    ts = t0.join(t1, on=["session_date", "product"], how="inner").join(
        t2, on=["session_date", "product"], how="inner"
    )

    return ts.with_columns(
        [
            # 斜率：标准化近月-远月 spread
            ((pl.col("c0") - pl.col("c2")) / pl.col("c0")).alias("ts_slope"),
            # 曲率：butterfly；正值表示中间隆起
            (pl.col("c0") - 2 * pl.col("c1") + pl.col("c2")).alias("ts_curvature"),
        ]
    )


ts_df = compute_term_structure_features(futures)

print("\nTerm structure features:")
ts_df.select(["session_date", "product", "ts_slope", "ts_curvature"]).tail(8)

# %% [markdown]
# ## 1.4 展示不同品种的 Carry

# %%
# 使用 21 日 EMA 平滑 carry，便于可视化
carry_smooth = carry_df.sort(["product", "session_date"]).with_columns(
    pl.col("roll_yield_ann")
    .ewm_mean(span=21, ignore_nulls=True)
    .over("product")
    .alias("carry_ema21")
)

fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=[f"{p} — Annualized Roll Yield" for p in PRODUCTS],
    vertical_spacing=0.12,
    horizontal_spacing=0.08,
)

for idx, product in enumerate(PRODUCTS):
    row, col = idx // 2 + 1, idx % 2 + 1
    subset = carry_smooth.filter(pl.col("product") == product)
    fig.add_trace(
        go.Scatter(
            x=subset["session_date"].to_list(),
            y=subset["carry_ema21"].to_list(),
            name=product,
            fill="tozeroy",
        ),
        row=row,
        col=col,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=row, col=col)

fig.update_layout(height=500, title="Carry (Roll Yield) Across Products", showlegend=False)
fig.update_yaxes(title_text="Roll Yield (ann.)", row=1, col=1)
fig.update_yaxes(title_text="Roll Yield (ann.)", row=2, col=1)
fig.show()

# %% [markdown]
# **结果解读**：CL 等大宗商品出现 backwardation（正 carry）通常意味着供应偏紧。
# GC 和 ZN 经常处于 contango。ES carry 反映持有成本关系，即股息减融资成本。
#
# **Crypto funding rate** 使用不同时间周期，每 8 小时结算，且波动率更高。
# 完整处理见 `crypto_perps_funding` 案例研究。
#
# **完整流水线**：`cme_futures` 案例研究将这些特征应用于全部 30 个 CME 品种，
# 并正确处理换月和横截面排名。

# %% [markdown]
# ### 书中图表：横截面 Roll Yield 快照
#
# 加载全部 CME 品种，并按幅度排序，绘制单日年化 roll yield 快照，
# 即第 8.3 节的典型 carry 信号。

# %%
import matplotlib.pyplot as plt

# 加载全部品种，构建横截面
all_futures = ensure_df(load_cme_futures(tenors=[0, 1]))

# 为全部品种计算 roll yield
all_carry = compute_roll_yield(all_futures)

# 选择覆盖率较好的代表日期，即品种数最多的最近日期
date_counts = all_carry.group_by("session_date").len().sort("len", descending=True)
len_max = date_counts["len"].max() if len(date_counts) > 0 else 0
max_products = len_max if isinstance(len_max, int) else 0
min_products = min(15, max_products) if max_products > 0 else 1
snapshot_date = date_counts.filter(pl.col("len") >= min_products)["session_date"].max()

snapshot = (
    all_carry.filter(pl.col("session_date") == snapshot_date)
    .select(["product", "roll_yield_ann"])
    .drop_nulls()
    .sort("roll_yield_ann")
)

print(f"Snapshot date: {snapshot_date}")
print(f"Products: {len(snapshot)}")

# %%
# 用于填充样式的板块映射
SECTORS = {
    "CL": "Energy",
    "HO": "Energy",
    "NG": "Energy",
    "RB": "Energy",
    "GC": "Gold/Silver",
    "SI": "Gold/Silver",
    "HG": "Metals",
    "PA": "Metals",
    "PL": "Metals",
    "ZC": "Agriculture",
    "ZS": "Agriculture",
    "ZW": "Agriculture",
    "ZM": "Agriculture",
    "ZL": "Agriculture",
    "KC": "Agriculture",
    "CT": "Agriculture",
    "SB": "Agriculture",
    "CC": "Agriculture",
    "LC": "Agriculture",
    "LH": "Agriculture",
    "FC": "Agriculture",
    "ES": "Financials",
    "NQ": "Financials",
    "YM": "Financials",
    "RTY": "Financials",
    "ZN": "Rates",
    "ZB": "Rates",
    "ZF": "Rates",
    "ZT": "Rates",
    "GE": "Rates",
    "6E": "FX",
    "6J": "FX",
    "6B": "FX",
    "6A": "FX",
    "6C": "FX",
    "6S": "FX",
}
SECTOR_GRAYS = {
    "Energy": "0.15",
    "Gold/Silver": "0.30",
    "Metals": "0.40",
    "Agriculture": "0.55",
    "Financials": "0.70",
    "Rates": "0.80",
    "FX": "0.90",
}

# %%
# 绘制横截面 roll yield 快照
products = snapshot["product"].to_list()
yields = snapshot["roll_yield_ann"].to_list()
colors = [SECTOR_GRAYS.get(SECTORS.get(p, "Other"), "0.50") for p in products]

fig_mpl, ax = plt.subplots(figsize=(12, 5))

bars = ax.bar(range(len(products)), yields, color=colors, edgecolor="black", linewidth=0.5)
ax.set_xticks(range(len(products)))
ax.set_xticklabels(products, fontsize=7, rotation=45, ha="right")
ax.axhline(y=0, color="black", linewidth=0.8)
ax.set_ylabel("Annualized Roll Yield")
ax.set_title(f"Annualized Roll Yield Across CME Products ({snapshot_date})")

# %%
# 标注与图例
y_max, y_min = (max(yields), min(yields)) if yields else (0.1, -0.1)
ax.text(
    len(products) * 0.75,
    y_max * 0.7,
    "Backwardation\n(holder earns)",
    ha="center",
    va="center",
    fontsize=8,
    style="italic",
    color="0.3",
)
ax.text(
    len(products) * 0.25,
    y_min * 0.7,
    "Contango\n(holder pays)",
    ha="center",
    va="center",
    fontsize=8,
    style="italic",
    color="0.3",
)

# 紧凑板块图例
unique_sectors = sorted(set(SECTORS.get(p, "Other") for p in products))
legend_handles = [
    plt.Rectangle((0, 0), 1, 1, fc=SECTOR_GRAYS.get(s, "0.50"), ec="black", lw=0.5)
    for s in unique_sectors
]
ax.legend(
    legend_handles,
    unique_sectors,
    loc="upper left",
    fontsize=7,
    frameon=False,
    ncol=len(unique_sectors),
)

plt.show()

# 持久化源数据，使 `book/08_financial_features/figures/scripts/generate_figure_8_4_*.py`
# 无需重新执行本 notebook 即可按印刷分辨率渲染；对应 Hard Rule 15。
_FIG_8_4_ARTIFACT = (
    get_chapter_dir(8) / "output" / "book_figure_artifacts" / "figure_8_4_carry_roll_yield.parquet"
)
_FIG_8_4_ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
snapshot.with_columns(pl.lit(snapshot_date).alias("snapshot_date")).write_parquet(_FIG_8_4_ARTIFACT)

# %% [markdown]
# ---
#
# # 第二部分：跨资产结构与 Relative Value
#
# 跨资产特征对工具*之间*的关系建模：
# - **Rolling beta**：对市场、板块等共同因子的敏感度
# - **Lead-lag**：不同市场之间的时间结构
# - **Relative value**：相对于同类均值的偏离，并计算 Z-score

# %% [markdown]
# ## 2.1 加载 ETF 数据

# %%
from data import load_etfs

etfs = load_etfs().sort(["symbol", "timestamp"])

if ETF_START_DATE:
    etfs = etfs.filter(pl.col("timestamp") >= datetime.strptime(ETF_START_DATE, "%Y-%m-%d"))

# 使用市场、板块、债券和黄金子集进行跨资产分析
CA_SYMBOLS = ["SPY", "QQQ", "XLF", "XLE", "XLK", "XLV", "TLT", "GLD"]
ca_etfs = etfs.filter(pl.col("symbol").is_in(CA_SYMBOLS)).sort(["symbol", "timestamp"])

print(f"Cross-asset universe: {ca_etfs['symbol'].n_unique()} assets, {len(ca_etfs):,} rows")

# %% [markdown]
# ## 2.2 相对于市场的 Rolling Beta
#
# Rolling beta 衡量对市场因子随时间变化的敏感度：
#
# $$\beta_{t,a} = \frac{\text{Cov}(r_a, r_m)_t}{\text{Var}(r_m)_t}$$

# %%
from ml4t.engineer.features.cross_asset import beta_to_market

# 计算收益率
ca_returns = ca_etfs.with_columns(pl.col("close").pct_change().over("symbol").alias("ret"))

# 使用 SPY 收益作为市场因子
spy_ret = ca_returns.filter(pl.col("symbol") == "SPY").select(
    pl.col("timestamp"), pl.col("ret").alias("market_ret")
)

# 将市场收益合并到全部 ETF
ca_with_market = ca_returns.join(spy_ret, on="timestamp", how="inner")

# 63 日 rolling beta
beta_df = ca_with_market.with_columns(
    beta_to_market("ret", "market_ret", window=63).alias("beta_63d")
)

# 展示最近横截面
latest = beta_df["timestamp"].max()
print(f"Rolling 63-day Beta to SPY ({latest}):")
(
    beta_df.filter(pl.col("timestamp") == latest)
    .select(["symbol", "beta_63d"])
    .sort("beta_63d", descending=True)
)

# %% [markdown]
# ## 2.3 Beta 调整后的残差动量
#
# 减去市场贡献，分离资产特有动量：
#
# $$r^{\text{resid}}_{t,a} = r_{t,a} - \beta_{t,a} \cdot r_{t,m}$$

# %%
# 计算残差收益与残差动量
resid_mom_df = (
    beta_df.with_columns(
        (pl.col("ret") - pl.col("beta_63d") * pl.col("market_ret")).alias("resid_ret")
    )
    .sort(["symbol", "timestamp"])
    .with_columns(
        [
            pl.col("ret").rolling_sum(21).over("symbol").alias("raw_mom_21d"),
            pl.col("resid_ret").rolling_sum(21).over("symbol").alias("resid_mom_21d"),
        ]
    )
)

# 比较最近日期的原始动量与残差动量
print(f"\nRaw vs Residual 21d Momentum ({latest}):")
(
    resid_mom_df.filter(pl.col("timestamp") == latest)
    .select(["symbol", "raw_mom_21d", "resid_mom_21d", "beta_63d"])
    .sort("resid_mom_21d", descending=True)
)

# %% [markdown]
# **结果解读**：XLK、QQQ 等高 beta ETF 经常表现出较强原始动量，
# 但大部分由市场驱动。残差动量分离 ETF 特有部分，
# 对轮动策略更有用。

# %% [markdown]
# ## 2.4 Lead-Lag 相关

# %%
# Lead-lag：SPY 是否领先板块 ETF？
# 计算时点 t 的 SPY 收益与 t+lag 的板块收益之间的相关
sectors = ["XLF", "XLE", "XLK", "XLV"]

for sector in sectors:
    sector_ret = ca_returns.filter(pl.col("symbol") == sector).select(
        pl.col("timestamp"), pl.col("ret").alias("sector_ret")
    )
    paired = spy_ret.join(sector_ret, on="timestamp", how="inner").drop_nulls()

    if len(paired) > 252:
        # 滞后相关：SPY_t 与 Sector_{t+1}
        corr_0 = paired.select(pl.corr("market_ret", "sector_ret")).item()
        # Lag 1：平移板块收益
        paired_lag = paired.with_columns(pl.col("sector_ret").shift(-1).alias("sector_ret_lag1"))
        corr_1 = paired_lag.drop_nulls().select(pl.corr("market_ret", "sector_ret_lag1")).item()
        print(f"  SPY → {sector}: contemporaneous={corr_0:.3f}, lag-1={corr_1:.3f}")

# %% [markdown]
# **结果解读**：如果 lag-1 相关，即 SPY_t 与 Sector_{t+1}，明显为正，
# SPY 可能领先板块。如果该领先关系真实，且不是陈旧报价造成的伪影，
# 例如低流动性板块 ETF 比 SPY 更早停止交易，则可能形成可交易信号。
# 必须确认领先工具在所谓“领先”时间戳确实发生交易。

# %% [markdown]
# ## 2.5 相对于同类均值的偏离（Relative Value Z-Score）
#
# 对每只 ETF，计算其收益偏离横截面均值的程度：
#
# $$z_{t,a} = \frac{r_{t,a} - \bar{r}_t}{\sigma_t}$$

# %%
# 21 日动量的横截面 Z-score
cs_mom = ca_returns.sort(["symbol", "timestamp"]).with_columns(
    pl.col("ret").rolling_sum(21).over("symbol").alias("mom_21d")
)

cs_zscore = cs_mom.with_columns(
    (
        (pl.col("mom_21d") - pl.col("mom_21d").mean().over("timestamp"))
        / pl.col("mom_21d").std().over("timestamp")
    ).alias("mom_21d_zscore")
)

print(f"\nRelative value z-scores ({latest}):")
(
    cs_zscore.filter(pl.col("timestamp") == latest)
    .select(["symbol", "mom_21d", "mom_21d_zscore"])
    .sort("mom_21d_zscore", descending=True)
)

# %% [markdown]
# **结果解读**：Relative-value Z-score 用于识别偏离同类资产的标的。
# Z-score 为 +2 表示该资产 21 日动量高于横截面均值两个标准差。
# 根据策略设计，它可以作为均值回归候选，也可以确认突破。

# %% [markdown]
# **完整流水线**：`etfs` 案例（`case_studies/etfs/03_financial_features`）
# 将跨资产特征应用于完整的 100 只 ETF universe。
# `fx_pairs` 案例对货币对使用类似 relative value 特征。

# %% [markdown]
# ---
#
# # 第三部分：Options-Implied 特征
#
# 期权编码了市场对未来结果的概率评估。
# 以下四个主要特征分别捕捉不同信息：
#
# | 特征 | 衡量内容 | 角色 |
# |---------|-----------------|------|
# | ATM IV | 未来预期波动率 | State |
# | Risk reversal（25$\delta$ skew） | 方向性恐慌/乐观程度 | State |
# | IV 期限结构斜率 | 短期与长期压力对比 | State |
# | VRP（IV 减 RV） | 方差风险溢价 | Signal/state |

# %% [markdown]
# ## 3.1 加载期权与股票数据

# %%
from data import load_sp500_daily_bars, load_sp500_options_eda

options: pl.DataFrame = ensure_df(
    load_sp500_options_eda(
        symbols=OPT_SYMBOLS,
        start_date=OPTIONS_START_DATE,
        include_greeks=True,
    )
)
# 质量过滤：只保留已收敛 IV
options = options.filter(pl.col("iv_convergence") == "Converged")

equities: pl.DataFrame = ensure_df(
    load_sp500_daily_bars(
        symbols=OPT_SYMBOLS,
        start_date=OPTIONS_START_DATE,
    )
)

print(f"Options: {len(options):,} rows, {options['symbol'].n_unique()} assets")
print(f"Date range: {options['timestamp'].min()} to {options['timestamp'].max()}")
print(f"Equities: {len(equities):,} rows")

# %% [markdown]
# ## 3.2 平值隐含波动率（ATM Implied Volatility）
#
# ATM IV 表示市场对未来波动率的预期。选择 delta 接近 0.50、
# DTE 为 25-35 天的合约，构建稳定的 30 日指标。


# %%
def compute_atm_iv(
    df: pl.DataFrame,
    dte_range: tuple[int, int] = (25, 35),
    moneyness_range: tuple[float, float] = (0.98, 1.02),
) -> pl.DataFrame:
    """
    逐标的、逐日计算 ATM implied volatility。

    选择接近 ATM、距到期约 30 天的 call。
    """
    return (
        df.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
        .filter(pl.col("moneyness").is_between(*moneyness_range))
        .filter(pl.col("days_to_maturity").is_between(*dte_range))
        .filter(pl.col("call_put") == "C")
        # 每日、每个资产选择最接近 ATM 的 strike
        .with_columns((pl.col("moneyness") - 1.0).abs().alias("atm_dist"))
        .sort(["timestamp", "symbol", "atm_dist"])
        .group_by(["timestamp", "symbol"])
        .first()
        .select(["timestamp", "symbol", "underlying_price", "implied_vol"])
        .rename({"implied_vol": "iv_atm_30"})
        .sort(["symbol", "timestamp"])
    )


atm_iv = compute_atm_iv(options)
print(f"ATM IV: {len(atm_iv):,} rows")
atm_iv.head(5)

# %% [markdown]
# ## 3.3 风险逆转（Risk Reversal / 25-Delta Skew）
#
# Risk reversal 衡量方向性 skew，即下行保护相对于上行保护的价格：
#
# $$\mathrm{RR}_{25\delta} = IV_{25\delta,\,\mathrm{put}} - IV_{25\delta,\,\mathrm{call}}$$
#
# 正值表示 put 更昂贵，反映 crash fear。


# %%
def compute_risk_reversal(
    df: pl.DataFrame,
    dte_range: tuple[int, int] = (25, 35),
    otm_put_range: tuple[float, float] = (0.93, 0.97),
    otm_call_range: tuple[float, float] = (1.03, 1.07),
) -> pl.DataFrame:
    """
    计算 25-delta risk reversal，即 put IV - call IV。

    正值表示 put 更昂贵，即 bearish skew / crash fear。
    """
    df = df.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness")).filter(
        pl.col("days_to_maturity").is_between(*dte_range)
    )

    # 虚值看跌期权（OTM put）
    otm_puts = (
        df.filter((pl.col("call_put") == "P") & pl.col("moneyness").is_between(*otm_put_range))
        .group_by(["timestamp", "symbol"])
        .agg(pl.col("implied_vol").mean().alias("iv_put_25d"))
    )

    # 虚值看涨期权（OTM call）
    otm_calls = (
        df.filter((pl.col("call_put") == "C") & pl.col("moneyness").is_between(*otm_call_range))
        .group_by(["timestamp", "symbol"])
        .agg(pl.col("implied_vol").mean().alias("iv_call_25d"))
    )

    return (
        otm_puts.join(otm_calls, on=["timestamp", "symbol"], how="inner")
        .with_columns((pl.col("iv_put_25d") - pl.col("iv_call_25d")).alias("risk_reversal_25d"))
        .sort(["symbol", "timestamp"])
    )


rr_df = compute_risk_reversal(options)
print(f"Risk reversal: {len(rr_df):,} rows")
rr_df.head(5)

# %% [markdown]
# ## 3.4 IV 期限结构斜率
#
# 短期限 IV 与长期限 IV 的比值用于捕捉短期压力：
#
# $$\text{Term Slope} = \frac{IV_{\text{short}}}{IV_{\text{long}}}$$
#
# - $> 1$：倒挂，表示短期压力或对临近事件的担忧
# - $< 1$：正常 contango，表示市场平静


# %%
def compute_iv_term_slope(
    df: pl.DataFrame,
    short_dte: tuple[int, int] = (8, 30),
    long_dte: tuple[int, int] = (60, 180),
    moneyness_range: tuple[float, float] = (0.98, 1.02),
) -> pl.DataFrame:
    """
    计算 IV 期限结构斜率，即短期限 ATM IV / 长期限 ATM IV。
    """
    atm = (
        df.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
        .filter(pl.col("moneyness").is_between(*moneyness_range))
        .filter(pl.col("call_put") == "C")
    )

    short_iv = (
        atm.filter(pl.col("days_to_maturity").is_between(*short_dte))
        .group_by(["timestamp", "symbol"])
        .agg(pl.col("implied_vol").mean().alias("iv_short"))
    )

    long_iv = (
        atm.filter(pl.col("days_to_maturity").is_between(*long_dte))
        .group_by(["timestamp", "symbol"])
        .agg(pl.col("implied_vol").mean().alias("iv_long"))
    )

    EPSILON = 1e-10
    return (
        short_iv.join(long_iv, on=["timestamp", "symbol"], how="inner")
        .with_columns(
            (pl.col("iv_short") / pl.col("iv_long").clip(EPSILON, None)).alias("iv_term_slope")
        )
        .sort(["symbol", "timestamp"])
    )


term_df = compute_iv_term_slope(options)
print(f"IV term slope: {len(term_df):,} rows")
term_df.head(5)

# %% [markdown]
# ## 3.5 方差风险溢价（Variance Risk Premium，IV - RV）
#
# VRP 是隐含波动率与已实现波动率之差：
#
# $$\text{VRP}_t = IV_{30,\text{atm}} - RV_{20}$$
#
# VRP 通常为正，波动率卖方因承担风险而获得溢价。
# 当 VRP 异常宽（> 5 个波动率点）时，卖出波动率的预期收益更高；
# 当其压缩至 < 1 个点时，溢价基本被定价完毕。


# %%
def compute_vrp(
    iv_df: pl.DataFrame,
    equity_df: pl.DataFrame,
    rv_window: int = 20,
) -> pl.DataFrame:
    """
    计算 variance risk premium，即 ATM IV - realized vol。

    iv_df 必须包含 date、asset、iv_atm_30 字段。
    equity_df 必须包含 date、asset、close 字段。
    """
    # 根据股票收盘价计算年化已实现波动率
    rv = (
        equity_df.sort(["symbol", "timestamp"])
        .with_columns(
            (
                pl.col("close").pct_change().over("symbol").rolling_std(rv_window) * np.sqrt(252)
            ).alias("rv_20")
        )
        .select(["timestamp", "symbol", "rv_20"])
    )

    return (
        iv_df.join(rv, on=["timestamp", "symbol"], how="inner")
        .with_columns((pl.col("iv_atm_30") - pl.col("rv_20")).alias("vrp"))
        .sort(["symbol", "timestamp"])
    )


vrp_df = compute_vrp(atm_iv, equities)
print(f"VRP: {len(vrp_df):,} rows")
vrp_df.select(["timestamp", "symbol", "iv_atm_30", "rv_20", "vrp"]).tail(10)

# %% [markdown]
# ## 3.6 展示期权特征

# %%
# 选择一个标的进行可视化
viz_symbol = "AAPL" if "AAPL" in OPT_SYMBOLS else OPT_SYMBOLS[0]

# 合并所选标的的特征
viz_iv = atm_iv.filter(pl.col("symbol") == viz_symbol)
viz_rr = rr_df.filter(pl.col("symbol") == viz_symbol).select(["timestamp", "risk_reversal_25d"])
viz_term = term_df.filter(pl.col("symbol") == viz_symbol).select(["timestamp", "iv_term_slope"])
viz_vrp = vrp_df.filter(pl.col("symbol") == viz_symbol).select(["timestamp", "vrp"])

viz = (
    viz_iv.join(viz_rr, on="timestamp", how="left")
    .join(viz_term, on="timestamp", how="left")
    .join(viz_vrp, on="timestamp", how="left")
)

# %%
fig = make_subplots(
    rows=4,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        f"{viz_symbol} — ATM IV (30d)",
        "Risk Reversal (25δ)",
        "IV Term Slope",
        "Variance Risk Premium (IV − RV)",
    ],
    vertical_spacing=0.06,
)

fig.add_trace(
    go.Scatter(x=viz["timestamp"].to_list(), y=viz["iv_atm_30"].to_list(), name="ATM IV"),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=viz["timestamp"].to_list(),
        y=viz["risk_reversal_25d"].to_list(),
        name="RR 25δ",
        fill="tozeroy",
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)

fig.add_trace(
    go.Scatter(
        x=viz["timestamp"].to_list(),
        y=viz["iv_term_slope"].to_list(),
        name="Term Slope",
    ),
    row=3,
    col=1,
)
fig.add_hline(y=1, line_dash="dash", line_color="gray", row=3, col=1)
fig.add_trace(
    go.Scatter(
        x=viz["timestamp"].to_list(),
        y=viz["vrp"].to_list(),
        name="VRP",
        fill="tozeroy",
    ),
    row=4,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color="gray", row=4, col=1)

fig.update_layout(height=700, title=f"Options-Implied Features — {viz_symbol}", showlegend=False)
fig.update_yaxes(title_text="IV", row=1, col=1)
fig.update_yaxes(title_text="RR 25d", row=2, col=1)
fig.update_yaxes(title_text="Short/Long", row=3, col=1)
fig.update_yaxes(title_text="VRP", row=4, col=1)
fig.show()

# %% [markdown]
# **结果解读**：
# - ATM IV 在市场压力期明显上升，如 COVID crash，是关键状态变量
# - 正 risk reversal 表示 put 需求上升，即 crash fear
# - Term slope > 1 表示期限结构倒挂，反映短期事件风险
# - VRP > 0 属于常态；极端 VRP 表示卖出波动率机会更有吸引力
#
# **基于 OI 的特征**，如 dealer gamma 和 positioning，在概念上很有价值，
# 但需要当前数据集不具备的细粒度 open interest 数据。
# `22_sp500_equities_option_analytics_features` 中的 aggregate Greeks 方法
# 提供了可行代理。
#
# **曲面稳定性**：如果 quote 选择策略，包括 delta 口径、插值方法和期限映射，
# 在回测中途发生变化，全部期权派生特征都会受到污染。
# 特征与构造选择应同步进行版本管理。

# %% [markdown]
# ---
#
# # 总结
#
# ## 特征家族
#
# | 家族 | 主要特征 | 所需数据 | 主要角色 |
# |--------|-------------|---------------|-------------|
# | **Carry** | Roll yield、funding rate | 多 tenor futures、perps | Signal |
# | **期限结构** | Slope、curvature | 3 个以上 tenor | Signal/state |
# | **跨资产** | Beta、lead-lag、relative value | 多资产价格 | Signal |
# | **Options-Implied** | ATM IV、skew、VRP、term slope | Options chain | State |
#
# ## 实现规则
#
# 1. **Carry 需要配对 tenor**：缺少次近月合约会产生 NaN carry
# 2. **Beta 窗口会影响结果**：21 日适合快速 regime，63 日适合稳定估计
# 3. **Lead-lag 可能是伪关系**：验证领先关系不是陈旧报价伪影
# 4. **期权特征需要曲面策略**：对构造选择进行版本管理
# 5. **VRP 通常为正**：负 VRP 属于极端且有信息的状态
#
# ## 实务要点
#
# 1. **Carry 因资产类别而异**：上图中 CL 更接近 backwardation，GC 更接近 contango，
#    与第 8.3 节讨论的资产特有驱动一致，即供应紧张与持有成本的区别
# 2. **残差动量分离特质收益**：减去 $\beta_{t,a} r_{t,m}$，
#    可以从每只 ETF 收益中移除市场成分。残差动量 IC 是否高于原始动量，
#    将在第 11 章之后的 `etfs` 案例中评估；本 notebook 只演示构造方法
# 3. **Options-implied 特征属于状态而不是信号**：应用它们对更快信号进行条件化
# 4. **曲面稳定性不可放宽**：回测中途更改 quote 口径会令全部期权特征失效
#
# ## 后续 Notebooks
#
# - `04_fundamentals_macro_calendar`：基本面、宏观与日历编码
# - `case_studies/cme_futures`：完整的 30 品种期货流水线
# - `case_studies/sp500_equity_option_analytics`：完整股票与期权流水线
# - `case_studies/sp500_options`：期权 straddle 策略流水线
