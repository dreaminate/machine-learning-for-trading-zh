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
# <a id="structural-and-cross-instrument-features"></a>
#
# # 结构性与跨品种特征
#
# **第 8 章：特征工程**
# **对应正文**：第 8.3 节 - 结构性与跨品种特征
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 notebook 演示需要**单一资产价格序列之外的数据**才能构建的特征，
# 包括期限结构、跨品种关系与衍生品隐含量。这些特征编码的信息
# 无法从任何单独的价格历史中观察到。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 根据期货期限结构数据计算 carry（展期收益）
# 2. 构建跨资产 beta 与领先—滞后相关特征
# 3. 提取期权隐含特征：ATM IV、risk reversal、IV 期限结构、VRP
# 4. 理解期权特征对波动率曲面稳定性的要求
#
# <a id="feature-families-covered"></a>
#
# ## 本 notebook 涵盖的特征家族
#
# | 家族 | 代表性特征 | 数据源 |
# |--------|------------------------|-------------|
# | **Carry 与期限结构** | Roll yield、曲线斜率/曲率 | CME 期货 |
# | **跨资产结构** | Rolling beta、lead-lag、relative value | ETF |
# | **期权隐含** | ATM IV、risk reversal、VRP、term slope | S&P 500 期权 |
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 所有示例均使用**真实数据**：CME 期货、ETF 和 S&P 500 期权。

# %%
"""结构性与跨品种特征：carry、跨资产和期权隐含特征家族。"""

from __future__ import annotations

from datetime import datetime
from typing import cast

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils.paths import get_chapter_dir

# 导入 utils.style 会注册并启用 ML4T Plotly 模板
#（包含项目配色、字体和网格线），并将其设为仓库默认样式，因此下方所有 Plotly
# 图表都会沿用书中的样式；matplotlib 则通过 matplotlibrc 设置样式。
from utils.style import COLORS, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
SEED = 42
FUTURES_START_DATE = ""
ETF_START_DATE = ""
OPT_SYMBOLS = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "BA", "XOM", "KO"]
OPTIONS_START_DATE = "2019-01-01"


# %%
def ensure_df(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """将加载器输出统一转换为 notebook 使用的立即求值 DataFrame。"""
    return cast(pl.DataFrame, df.collect() if isinstance(df, pl.LazyFrame) else df)


# %% [markdown]
# ---
#
# <a id="part-1-carry-and-term-structure"></a>
#
# # 第一部分：Carry 与期限结构
#
# Carry 特征编码**风险补偿**：在价格不变时，持有头寸所获得的收益。
# 期货中的 Roll yield 是典型示例。
#
# 核心公式：
#
# $$\text{carry}_{t,c} = \frac{F_{t,c}^{\text{near}} - F_{t,c}^{\text{far}}}{F_{t,c}^{\text{near}}} \times \frac{365}{\Delta T}$$
#
# - 正 carry（backwardation）：近月合约高于远月合约，因此持仓者通过展期获得收益
# - 负 carry（contango）：近月合约低于远月合约，因此持仓者展期时需要付出成本

# %% [markdown]
# <a id="load-futures-data"></a>
#
# ## 加载期货数据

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
print(f"Products: {futures['product'].unique().sort().to_list()}")
print(f"Tenors: {futures['tenor'].unique().sort().to_list()}")
print(f"Date range: {futures['session_date'].min()} to {futures['session_date'].max()}")

# %% [markdown]
# <a id="roll-yield-manual-implementation"></a>
#
# ## Roll Yield（手动实现）
#
# Roll yield 是近月与远月合约价差的年化值。
# 这里将不同期限转换为列，再计算价差。


# %%
def compute_roll_yield(df: pl.DataFrame) -> pl.DataFrame:
    """
    根据期限 0（近月）和期限 1（远月）计算年化 roll yield。

    Roll yield = (F_near - F_far) / F_near * (365 / DeltaT)

    近似设定 DeltaT ≈ 30 天（典型的月度换月周期）。

    读取 ``raw_close``，而非调整后的序列。期限结构是同期不同期限*价格水平*之间的价差；
    比例调整后的序列将每个期限累积的换月历史融入其价格水平，而这并不是期限曲线。
    """
    front = df.filter(pl.col("tenor") == 0).select(
        ["session_date", "product", pl.col("raw_close").alias("close_front")]
    )
    deferred = df.filter(pl.col("tenor") == 1).select(
        ["session_date", "product", pl.col("raw_close").alias("close_deferred")]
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
# <a id="term-structure-slope-and-curvature"></a>
#
# ## 期限结构斜率与曲率
#
# 使用三个期限还可以提取斜率与曲率：
#
# - **斜率**：$(F_0 - F_2) / F_0$，表示期限结构的整体方向
# - **曲率**：$F_0 - 2 \cdot F_1 + F_2$，表示蝶式形态


# %%
def compute_term_structure_features(df: pl.DataFrame) -> pl.DataFrame:
    """根据三期限结构计算斜率与曲率。"""
    # 同期各期限价格水平 → raw_close（见 compute_roll_yield 中的说明）。
    t0 = df.filter(pl.col("tenor") == 0).select(
        ["session_date", "product", pl.col("raw_close").alias("c0")]
    )
    t1 = df.filter(pl.col("tenor") == 1).select(
        ["session_date", "product", pl.col("raw_close").alias("c1")]
    )
    t2 = df.filter(pl.col("tenor") == 2).select(
        ["session_date", "product", pl.col("raw_close").alias("c2")]
    )

    ts = t0.join(t1, on=["session_date", "product"], how="inner").join(
        t2, on=["session_date", "product"], how="inner"
    )

    return ts.with_columns(
        [
            # 斜率：标准化的近月—远月价差
            ((pl.col("c0") - pl.col("c2")) / pl.col("c0")).alias("ts_slope"),
            # 曲率：蝶式形态；正值表示中间期限隆起
            (pl.col("c0") - 2 * pl.col("c1") + pl.col("c2")).alias("ts_curvature"),
        ]
    )


ts_df = compute_term_structure_features(futures)

print("\nTerm structure features:")
ts_df.select(["session_date", "product", "ts_slope", "ts_curvature"]).tail(8)

# %% [markdown]
# <a id="visualize-carry-across-products"></a>
#
# ## 可视化不同品种的 Carry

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
    subplot_titles=[f"{p}: annualized roll yield" for p in PRODUCTS],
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
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=row, col=col)

fig.update_layout(height=500, title="Carry (Roll Yield) Across Products", showlegend=False)
fig.update_yaxes(title_text="Roll Yield (ann.)", row=1, col=1)
fig.update_yaxes(title_text="Roll Yield (ann.)", row=2, col=1)
show_plotly_with_alt(
    fig,
    (
        "A two-by-two grid of annualized roll yield, one panel per product, over roughly "
        "fifteen years to the mid-2020s, each drawn against a dashed zero line. Each panel "
        "has its own vertical scale and they differ greatly, so only the position relative "
        "to zero is comparable between panels. ES oscillates tightly above zero for the "
        "first stretch, sits near zero in the late 2010s, spikes upward around 2020 and "
        "then settles into a sustained band below zero for the final years. CL is close to "
        "zero for most of the span apart from dips below it in the mid-2010s and one "
        "isolated plunge in 2020 that reaches far beyond anything else in the grid and "
        "sets that panel's scale on its own. GC hugs zero early, then swings increasingly "
        "far below it from the early 2020s with tall recoveries above zero in between. ZN "
        "crosses zero rapidly and symmetrically across the whole span, with its widest "
        "swings in the mid-2010s and a visibly calmer stretch after 2020."
    ),
)

# %% [markdown]
# 四个面板中的数值幅度差异很大，因此各自使用不同的纵轴尺度，只有符号可以相互比较。
# 应统计正负符号，而不要根据面板高度来比较。

# %%
backwardation = (
    carry_df.drop_nulls("roll_yield_ann")
    .group_by("product")
    .agg(
        [
            (pl.col("roll_yield_ann") > 0).mean().alias("share_backwardated"),
            pl.col("roll_yield_ann").median().alias("median_roll_yield"),
            pl.len().alias("n_sessions"),
        ]
    )
    .sort("share_backwardated", descending=True)
)
print("share of sessions in backwardation (positive roll yield), by product:")
print(backwardation)

# %% [markdown]
# **解读**：应查看上方打印的占比，而不是比较采用四种不同尺度的面板高度。Backwardation 表示近月合约的交易价格
# 高于远月合约，因此持仓者展期可赚取差额；contango 则相反，持仓者需要付出成本。该表显示在这个样本中，
# 各品种处于零线两侧的频率。
#
# 常见解释应与数值并列参考，而不能取代数值。CL 这类能源合约出现 backwardation，通常被解读为实物供应紧张，
# 市场愿意为今天交割的一桶原油支付更高价格。黄金是典型的 contango 示例，因为仓储和融资成本占主导，
# 且没有便利收益抵消这些成本。ZN 这类票据的息票与融资利率相抵，因此其符号取决于两者之差。ES 则取决于股息
# 与融资之间的持有成本关系。该表用于检验本样本是否符合这些解释；样本如此短，无法据此确定任何一项解释。
#
# **加密资产资金费率**采用不同的时间周期（每 8 小时结算），波动率也高得多。
# 完整处理见 `crypto_perps_funding` 案例研究。
#
# **完整流水线**：`cme_futures` 案例研究将这些特征应用于全部 30 个 CME 品种，
# 并正确处理换月和横截面排名。

# %% [markdown]
# <a id="book-figure-cross-sectional-roll-yield-snapshot"></a>
#
# ### 书中图表：横截面 Roll Yield 快照
#
# 加载所有 CME 品种，并绘制某一日期的年化 Roll yield 快照，按幅度排序；这是本节典型的 carry 信号。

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

# %% [markdown]
# bar、市场状态注释和板块图例在同一单元格中构建，因为 inline 后端会在创建图形的单元格结束时输出图形；
# 如果将图例拆到后续单元格，图形就会先显示，之后才添加图例。

# %%
products = snapshot["product"].to_list()
yields = snapshot["roll_yield_ann"].to_list()
colors = [SECTOR_GRAYS.get(SECTORS.get(p, "Other"), "0.50") for p in products]

fig_mpl, ax = plt.subplots(figsize=(12, 5))
ax.bar(range(len(products)), yields, color=colors, edgecolor="black", linewidth=0.5)
ax.set_xticks(range(len(products)))
ax.set_xticklabels(products, fontsize=7, rotation=45, ha="right")
ax.axhline(y=0, color="black", linewidth=0.8)
ax.set_ylabel("Annualized Roll Yield")
ax.set_title(f"Annualized Roll Yield Across CME Products ({snapshot_date})")

# 标注市场状态
y_max, y_min = (max(yields), min(yields)) if yields else (0.1, -0.1)
text_kw = dict(ha="center", va="center", fontsize=8, style="italic", color="0.3")
ax.text(len(products) * 0.75, y_max * 0.7, "Backwardation\n(holder earns)", **text_kw)
ax.text(len(products) * 0.25, y_min * 0.7, "Contango\n(holder pays)", **text_kw)

# 用紧凑的板块图例区分灰度填充
unique_sectors = sorted(set(SECTORS.get(p, "Other") for p in products))
legend_handles = [
    plt.Rectangle((0, 0), 1, 1, fc=SECTOR_GRAYS.get(s, "0.50"), ec="black", lw=0.5)
    for s in unique_sectors
]
ax.legend(legend_handles, unique_sectors, loc="upper left", fontsize=7, frameon=False, ncol=4)

show_with_alt(
    fig_mpl,
    (
        "A bar chart of annualized roll yield across the CME product set on a single "
        "snapshot date, sorted from most negative on the left to most positive on the "
        "right, with a solid line at zero. Bars are filled in shades of grey keyed to a "
        "sector legend across the top. Most products cluster in a shallow band just "
        "either side of zero. The left tail is led by a single agriculture contract "
        "reaching well below the rest, followed by two more agriculture bars. The right "
        "tail is dominated by one energy contract whose bar towers over everything else "
        "in the chart, several times the height of the next largest. Italic annotations "
        "label the region above zero as backwardation, where the holder earns, and the "
        "region below as contango, where the holder pays."
    ),
)

# %%
# 持久化保存数据，以便书中的图表脚本能够按印刷分辨率重新渲染。
_FIG_8_4_ARTIFACT = (
    get_chapter_dir(8) / "output" / "book_figure_artifacts" / "figure_8_4_carry_roll_yield.parquet"
)
_FIG_8_4_ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
snapshot.with_columns(pl.lit(snapshot_date).alias("snapshot_date")).write_parquet(_FIG_8_4_ARTIFACT)

# %% [markdown]
# ---
#
# <a id="part-2-cross-asset-structure-and-relative-value"></a>
#
# # 第二部分：跨资产结构与相对价值
#
# 跨资产特征对工具*之间*的关系建模：
# - **滚动 beta**：对市场、板块等共同因子的敏感度
# - **领先—滞后**：不同市场之间的时间结构
# - **相对价值**：相对于同类均值的偏离，并计算 Z-score

# %% [markdown]
# <a id="load-etf-data"></a>
#
# ## 加载 ETF 数据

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
# <a id="rolling-beta-to-market"></a>
#
# ## 对市场的滚动 beta
#
# 滚动 beta 衡量对市场因子的敏感度如何随时间变化：
#
# $$\beta_{t,a} = \frac{\text{Cov}(r_a, r_m)_t}{\text{Var}(r_m)_t}$$
#
# 面板将八只 ETF 纵向堆叠在同一张表中，滚动窗口必须在每只 ETF 的起点重新开始。否则，从第二只 ETF 起，每只 ETF 开头的窗口都会读到上一只的收益。连接操作不保证保留输入行序，因此先按标的和时间排序，再用 `.over("symbol")` 分组滚动。只有凑齐 63 个交易时段才报告 beta，这样 `beta_63d` 的每个有效值都代表完整的 63 日窗口。

# %%
from ml4t.engineer.features.cross_asset import beta_to_market

# 计算收益率
ca_returns = ca_etfs.with_columns(pl.col("close").pct_change().over("symbol").alias("ret"))

# 使用 SPY 收益作为市场因子
spy_ret = ca_returns.filter(pl.col("symbol") == "SPY").select(
    pl.col("timestamp"), pl.col("ret").alias("market_ret")
)

# 将市场收益连接到各只 ETF 的收益序列。
ca_with_market = ca_returns.join(spy_ret, on="timestamp", how="inner").sort(["symbol", "timestamp"])

# 按 ETF 分别计算 63 个交易时段的滚动 beta。
beta_df = ca_with_market.with_columns(
    beta_to_market("ret", "market_ret", window=63, min_periods=63).over("symbol").alias("beta_63d")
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
# <a id="beta-adjusted-residual-momentum"></a>
#
# ## 经 beta 调整的残差动量
#
# 减去市场贡献，分离资产特有的动量：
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
# **解读**：高 beta 的 ETF（XLK、QQQ）常表现出较强的原始动量，但这主要由市场驱动。
# 残差动量提取 ETF 自身的那部分动量，这正是轮动策略所需要的。

# %% [markdown]
# <a id="lead-lag-correlations"></a>
#
# ## 领先—滞后相关

# %% [markdown]
# SPY 是否领先板块 ETF？下方循环计算时点 t 的 SPY 收益与各板块在 t 加上一个滞后期后的收益之间的相关性；
# 因此，正滞后期上出现非零相关意味着 SPY 先动。

# %%
sectors = ["XLF", "XLE", "XLK", "XLV"]

for sector in sectors:
    sector_ret = ca_returns.filter(pl.col("symbol") == sector).select(
        pl.col("timestamp"), pl.col("ret").alias("sector_ret")
    )
    paired = spy_ret.join(sector_ret, on="timestamp", how="inner").drop_nulls()

    if len(paired) > 252:
        # 滞后相关：SPY_t 与 Sector_{t+1}
        corr_0 = paired.select(pl.corr("market_ret", "sector_ret")).item()
# 滞后 1 期：平移板块收益
        paired_lag = paired.with_columns(pl.col("sector_ret").shift(-1).alias("sector_ret_lag1"))
        corr_1 = paired_lag.drop_nulls().select(pl.corr("market_ret", "sector_ret_lag1")).item()
        print(f"  SPY → {sector}: contemporaneous={corr_0:.3f}, lag-1={corr_1:.3f}")

# %% [markdown]
# **解读**：如果 lag-1 相关（SPY_t 与 Sector_{t+1}）明显为正，SPY 可能领先板块；
# 若该领先关系真实，而非报价陈旧造成的伪影（例如低流动性板块 ETF 比 SPY 更早停止交易），
# 则可能构成可交易信号。必须确认领先工具在所谓的“领先”时间戳确实有成交。

# %% [markdown]
# <a id="deviation-from-peer-mean-relative-value-z-score"></a>
#
# ## 偏离同类均值（相对价值 Z-score）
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
# **解读**：相对价值 Z-score 用于识别偏离同类资产的标的。
# Z-score 为 +2 表示该资产 21 日动量高于横截面均值两个标准差。
# 根据策略设计，它可以作为均值回归候选，也可以确认突破。

# %% [markdown]
# **完整流水线**：`etfs` 案例（`case_studies/etfs/03_financial_features`）
# 将跨资产特征应用于完整的 100 只 ETF 资产池。
# `fx_pairs` 案例对货币对使用类似的相对价值特征。

# %% [markdown]
# ---
#
# <a id="part-3-options-implied-features"></a>
#
# # 第三部分：期权隐含特征
#
# 期权编码了市场对未来结果的概率评估。
# 以下四个主要特征分别捕捉不同的信息：
#
# | 特征 | 衡量内容 | 角色 |
# |---------|-----------------|------|
# | ATM IV | 未来预期波动率 | 状态 |
# | Risk reversal（25$\delta$ skew） | 方向性恐慌/乐观程度 | 状态 |
# | IV 期限结构斜率 | 短期与长期压力对比 | 状态 |
# | VRP（IV 减 RV） | 方差风险溢价 | 信号/状态 |

# %% [markdown]
# <a id="load-options-and-equity-data"></a>
#
# ## 加载期权与股票数据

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
# <a id="atm-implied-volatility"></a>
#
# ## ATM 隐含波动率
#
# ATM IV 是市场对期权存续期间未来波动率的预期。下方筛选依据是**moneyness**，而非 delta：`compute_atm_iv` 保留
# 行权价位于标的资产 `moneyness_range` 范围内、且到期时间位于 `dte_range` 范围内的看涨期权，然后每天选取行权价
# 最接近平值的合约。接近平值且到期时间约为一个月时，最接近平值的看涨期权 delta 通常约为 0.5；“the fifty-delta”
# 这一名称由此而来。但此处不会读取 delta，也不会根据 delta 选择合约。默认值见下方函数签名。


# %%
def compute_atm_iv(
    df: pl.DataFrame,
    dte_range: tuple[int, int] = (25, 35),
    moneyness_range: tuple[float, float] = (0.98, 1.02),
) -> pl.DataFrame:
    """
    计算每个标的每日的 ATM 隐含波动率。

    选择接近平值且距到期约 30 天的看涨期权。
    """
    return (
        df.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness"))
        .filter(pl.col("moneyness").is_between(*moneyness_range))
        .filter(pl.col("days_to_maturity").is_between(*dte_range))
        .filter(pl.col("call_put") == "C")
# 每日、每个标的选择最接近平值的行权价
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
# <a id="risk-reversal-25-delta-skew"></a>
#
# ## 风险逆转（25 Delta 偏斜）
#
# 风险逆转衡量方向性偏斜，即下行保护相对于上行的价格：
#
# $$\mathrm{RR}_{25\delta} = IV_{25\delta,\,\mathrm{put}} - IV_{25\delta,\,\mathrm{call}}$$
#
# 正值表示看跌期权更贵，反映市场对崩盘的担忧。


# %%
def compute_risk_reversal(
    df: pl.DataFrame,
    dte_range: tuple[int, int] = (25, 35),
    otm_put_range: tuple[float, float] = (0.93, 0.97),
    otm_call_range: tuple[float, float] = (1.03, 1.07),
) -> pl.DataFrame:
    """
    计算 25 delta 风险逆转，即 put IV - call IV。

    正值表示看跌期权更贵，即看跌偏斜/崩盘担忧。
    """
    df = df.with_columns((pl.col("strike") / pl.col("underlying_price")).alias("moneyness")).filter(
        pl.col("days_to_maturity").is_between(*dte_range)
    )

# 虚值看跌期权
    otm_puts = (
        df.filter((pl.col("call_put") == "P") & pl.col("moneyness").is_between(*otm_put_range))
        .group_by(["timestamp", "symbol"])
        .agg(pl.col("implied_vol").mean().alias("iv_put_25d"))
    )

# 虚值看涨期权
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
# <a id="iv-term-structure-slope"></a>
#
# ## IV 期限结构斜率
#
# 短期限 IV 与长期限 IV 的比值用于捕捉短期压力：
#
# $$\text{Term Slope} = \frac{IV_{\text{short}}}{IV_{\text{long}}}$$
#
# - $> 1$：期限结构倒挂，表示短期压力或对临近事件的担忧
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
# <a id="variance-risk-premium-iv---rv"></a>
#
# ## 方差风险溢价（IV - RV）
#
# 此处计算的 VRP 是前瞻隐含波动率与后视已实现波动率之差：
#
# $$\text{VRP}_t = IV_{30,\text{atm},t} - RV_{20,t}$$
#
# 其中，$RV_{20,t}$ 回看截至时点 $t$ 的 20 个交易日。已实现波动率部分由拆分调整后的收盘价构造；
# `compute_vrp` 中的说明解释了原因。
#
# 阅读这一数量前，应先明确它表示什么。它将**前瞻**的 30 日隐含波动率减去**后视**的 20 日已实现波动率，
# 因此两项描述的时间窗口不同，且几乎不重叠。它是同一天测得的两种波动率之差，并不是收益：这里没有买入或卖出
# 期权，也没有持仓到期。波动率卖方实际获得的收益，应将时点 t 报出的隐含波动率与*随后* 30 日的已实现波动率
# 进行比较；本特征并未计算这个数量。
#
# 明确这一点后，下方单元格将描述该价差的分布。应同时查看价差为正的交易日占比、中位数和均值。如果大多数日期
# 价差为正，但均值低于中位数，说明分布左偏：大多数时候数值小幅为正，偶尔出现的较大负值足以单独拉低均值。
# 打印出的最大正值和最小负值显示了偏斜程度；再往下的图中，单个标的也呈现同样情况：序列接近零线，
# 但纵向范围由一次深跌决定。
#
# 这种偏斜值得记住，因为它会使汇总统计量产生误导：均值与中位数对正负号给出不同判断，只报告其中一个就会描述
# 不同的序列。它也说明，基于这一价差构造的特征应视为状态变量，而不应直接当作信号。卖出波动率是否盈利是另一个
# 问题，需要使用上文的期限匹配计算，而不是这张表。还要注意，价差为正的交易日占比因标的而异：在把“价差为正”
# 作为决策依据前，应检查每个代码的占比是否都超过一半。


# %%
def compute_vrp(
    iv_df: pl.DataFrame,
    equity_df: pl.DataFrame,
    rv_window: int = 20,
) -> pl.DataFrame:
    """
    计算方差风险溢价，即 ATM IV - 已实现波动率。

    iv_df 必须包含以下列：timestamp、symbol、iv_atm_30
    equity_df 必须包含以下列：timestamp、symbol、close、adj_factor

    收益率使用 ``close * adj_factor`` 计算，而不是直接使用 ``close``。随附的日频 bar 数据将成交价格和累计拆股因子
    分别放在两列中，因此原始收盘价会在拆股生效日按拆股比例跳降：AAPL 在 2020-08-31 从 499.23 降至 129.04，
    这会在收益序列中形成 74% 的跌幅，并抬高所有包含该日的滚动窗口。先乘以 ``adj_factor`` 可恢复连续价格序列，
    该日的收益便会变成实际的 3% 涨幅。
    """
    if "adj_factor" not in equity_df.columns:
        raise KeyError(
            "equity_df needs adj_factor to build a split-continuous return series; "
            f"got {sorted(equity_df.columns)}"
        )

    rv = (
        equity_df.sort(["symbol", "timestamp"])
        .with_columns((pl.col("close") * pl.col("adj_factor")).alias("adj_close"))
        .with_columns(
            (
                pl.col("adj_close").pct_change().over("symbol").rolling_std(rv_window)
                * np.sqrt(252)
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
print(vrp_df.select(["timestamp", "symbol", "iv_atm_30", "rv_20", "vrp"]).tail(5))

# 常见说法认为这一溢价通常为正；应在本样本中检验这一点，而不是重复该说法。
print()
print("VRP sign, by symbol:")
print(
    vrp_df.drop_nulls("vrp")
    .group_by("symbol")
    .agg(
        [
            (pl.col("vrp") > 0).mean().alias("share_positive"),
            pl.col("vrp").median().alias("median_vrp"),
            pl.col("iv_atm_30").median().alias("median_iv"),
            pl.col("rv_20").median().alias("median_rv"),
            pl.len().alias("n"),
        ]
    )
    .sort("share_positive", descending=True)
)
_v = vrp_df.drop_nulls("vrp")["vrp"]
print(f"pooled share positive: {(_v > 0).mean():.3f}")
print(f"pooled median {_v.median():+.4f} against a mean of {_v.mean():+.4f}")
print(f"most positive {_v.max():+.3f}, most negative {_v.min():+.3f}")

# %% [markdown]
# <a id="visualize-options-features"></a>
#
# ## 可视化期权特征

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
        f"{viz_symbol}: ATM IV (30d)",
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
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)

fig.add_trace(
    go.Scatter(
        x=viz["timestamp"].to_list(),
        y=viz["iv_term_slope"].to_list(),
        name="Term Slope",
    ),
    row=3,
    col=1,
)
fig.add_hline(y=1, line_dash="dash", line_color=COLORS["neutral"], row=3, col=1)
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
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=4, col=1)

fig.update_layout(height=700, title=f"Options-implied features for {viz_symbol}", showlegend=False)
fig.update_yaxes(title_text="IV", row=1, col=1)
fig.update_yaxes(title_text="RR 25d", row=2, col=1)
fig.update_yaxes(title_text="Short/Long", row=3, col=1)
fig.update_yaxes(title_text="VRP", row=4, col=1)
show_plotly_with_alt(
    fig,
    (
        "Four stacked panels of options-implied features for one symbol, sharing a date "
        "axis across 2019 and 2020. The top panel plots at-the-money implied volatility, "
        "flat at a low level through 2019, spiking to its highest point of the window in "
        "the spring of 2020, falling back, then rising to a second lower peak in the "
        "autumn. The second fills the twenty-five delta risk reversal around a dashed "
        "zero line: positive for most of 2019 and early 2020, peaking as implied "
        "volatility does, then turning persistently negative from late summer 2020 with "
        "its deepest trough near the end. The third plots the implied volatility term "
        "slope, the ratio of short-dated to long-dated volatility, crossing a dashed "
        "reference line at one repeatedly across the window. The bottom panel fills the "
        "variance risk premium, implied volatility minus trailing realized volatility, "
        "around a dashed zero line: it sits above the line through much of 2019 and "
        "again from the autumn of 2020, dips below it in several short stretches, and "
        "carries one pronounced downward excursion in the spring of 2020 that reaches "
        "several times deeper than any other move in the panel."
    ),
)

# %% [markdown]
# **解读**：
# - 市场承压时（例如 COVID 崩盘期间），ATM IV 会飙升，因此它是一个状态变量。
# - 风险逆转为正表示看跌期权需求增加（市场担忧崩盘）。
# - 期限斜率 > 1 表示期限结构倒挂（存在近期事件风险）。
# - VRP > 0 属于常见情况；极端 VRP 则表明卖出波动率可能具有吸引力。
#
# **基于 OI 的特征**（做市商 gamma、持仓布局）在概念上很有价值，
# 但需要本数据集不提供的细粒度未平仓合约数据。`22_sp500_equities_option_analytics_features` 中的
# 汇总 Greeks 方法提供了可行的代理指标。
#
# **曲面稳定性**：如果报价筛选规则（delta 约定、插值方法、期限映射）在回测中途发生变化，
# 所有期权衍生特征都会受到污染。应将构造方案的版本与特征一同记录。

# %% [markdown]
# ---
#
# <a id="summary"></a>
#
# # 总结
#
# <a id="feature-families"></a>
#
# ## 特征家族
#
# | 家族 | 主要特征 | 所需数据 | 主要角色 |
# |--------|-------------|---------------|-------------|
# | **Carry** | Roll yield、funding rate | 多期限期货、永续合约 | 信号 |
# | **期限结构** | 斜率、曲率 | 3 个以上期限 | 信号/状态 |
# | **跨资产** | Beta、lead-lag、relative value | 多资产价格 | 信号 |
# | **期权隐含** | ATM IV、skew、VRP、term slope | 期权链 | 状态 |
#
# <a id="implementation-rules"></a>
#
# ## 实施规则
#
# 1. **Carry 需要成对期限**：缺少远月合约会导致 carry 为 NaN
# 2. **Beta 窗口很重要**：快速市场状态判断使用 21 日窗口，稳定估计使用 63 日窗口
# 3. **Lead-lag 可能是伪相关**：确认领先关系不是报价陈旧造成的伪影
# 4. **期权特征需要曲面规则**：对构造方案进行版本管理
# 5. **VRP 通常为正**：负 VRP 极端且具有信息量
#
# <a id="practical-takeaways"></a>
#
# ## 实践要点
#
# 1. **Carry 因资产类别而异**：在上方快照中，CL 的表现比 GC 更接近 backwardation。打印的占比可能支持也可能不支持
#    这一判断；应以表中数值为准，而不是本句，并将其视为单个样本的表现，而不是常见解释所描述的资产类别规律。
# 2. **残差动量可分离特质收益**：从每只 ETF 的收益中减去 $\beta_{t,a} r_{t,m}$，即可去除市场成分。
#    残差动量的 IC 是否高于原始动量，将在 `etfs` 案例研究中评估；本 notebook 只展示其构造方法。
# 3. **期权隐含特征是状态变量，而非信号**：用它们为更快的信号提供条件背景。
# 4. **曲面稳定性不可妥协**：回测中途改变报价约定会使所有期权特征失效。
#
# <a id="next-notebooks"></a>
#
# ## 后续 notebook
#
# - `04_fundamentals_macro_calendar`：基本面、宏观和日历编码
# - `case_studies/cme_futures`：覆盖 30 个品种的完整期货流水线
# - `case_studies/sp500_equity_option_analytics`：完整的股票与期权流水线
# - `case_studies/sp500_options`：期权跨式策略流水线
