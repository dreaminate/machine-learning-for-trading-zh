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
# <a id="spread-estimation-from-market-data"></a>
#
# # 基于市场数据估计点差
#
# **Docker 镜像**：`ml4t`
#
# **买卖价差**是买方当前愿意支付的最高价格与卖方愿意接受的最低价格之间的差额。必须立即成交的订单需要跨越这一价差，通常会承担其中约一半的成本；对多数策略而言，它是最大的单项交易成本。只有在持有报价数据时，点差才能直接观测到，而大多数历史数据集只有日开盘价、最高价、最低价、收盘价和成交量。
#
# 两种经典估计器可以仅凭这些日线数据还原点差。本 notebook 实现了这两种估计器，在可获得实际报价的市场上检验其结果，再将它们应用于另外六个没有报价数据的市场。由于所有市场使用相同的估计器，比较结果明确反映的是估计器输出，而不是实际观测到的交易成本。
#
# **学习目标：**
# - 使用 Corwin-Schultz 估计器根据日最高价和最低价估计点差，并说明该方法对高低价出现位置作了什么假设
# - 使用 Roll 估计器根据收益的序列协方差估计点差，并说明何时该协方差不再包含估计器所需的信息
# - 将估计器与实际报价进行比较，分别检查其是否正确地*排序*各品种、是否准确估计其*水平*，并报告两项结果
# - 比较不同频率记录的面板前，先将它们汇总到统一的日频网格
# - 识别两个成本数值何时使用不可直接比较的单位，并说明各自还需要哪些信息
#
# **书中对应内容：**第18章第18.3节
#
# **前置条件：**能够访问六个 OHLCV 数据集，以及包含微观结构字段的授权 NASDAQ-100 分钟线。

# %%
"""从市场数据估计点差，并按计量单位进行验证。"""

import logging

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from _cost_analysis import corwin_schultz_spread, roll_spread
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
from utils.paths import get_case_study_source_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 50
NQ100_SYMBOLS = 12
NQ100_START_DATE = "2021-10-01"
NQ100_END_DATE = "2021-12-31"
CS_WINDOW = 20
ROLL_WINDOW = 20

# %% [markdown]
# 各项设置的作用：
#
# - `MAX_SYMBOLS` 限制六个跨资产面板中每个面板贡献的品种数量。面板会筛选成交最活跃的品种，因为对几乎没有交易的品种进行点差估计，测到的主要是两笔交易之间的价格间隔。
# - `NQ100_SYMBOLS` 限制用于验证的 NASDAQ-100 品种数。12个品种仍是小样本，因此验证部分会据此报告相关性，不会暗示12个样本点能支持更高精度的结论。
# - `NQ100_START_DATE` 和 `NQ100_END_DATE` 界定验证所用的季度。分钟报价数据受许可限制且数据量较大；一个季度足以将估计器输出与实际报价比较。延长窗口只会改变样本，不会改变本节要说明的问题。
# - `CS_WINDOW` 和 `ROLL_WINDOW` 均设为20个交易时段，约为一个交易月。两种估计器都对含噪的逐期数值取平均，因此窗口长度需要在响应速度和噪声平滑程度之间取舍。窗口较短时，能更快跟踪点差扩大，但结果也更不稳定。

# %% [markdown]
# <a id="1-two-ohlcv-estimators"></a>
#
# ## 1. 两种 OHLCV 估计器
#
# Corwin-Schultz 估计器从日内极值的形成方式出发：最高价通常对应卖价处的成交，最低价通常对应买价处的成交，因此最高价与最低价的区间既包含一次点差，也包含真实价格变动。波动率会随时间区间长度变化，而点差不会；因此，比较一天和连续两天的价格区间，可以将两者区分开来。对于连续时段：
#
# $$
# \beta = \mathbb{E}\left[\sum_{j=1}^{2}
# \ln\left(\frac{H_j}{L_j}\right)^2\right], \qquad
# \gamma = \mathbb{E}\left[
# \ln\left(\frac{H_{[1,2]}}{L_{[1,2]}}\right)^2\right].
# $$
#
# 点差估计由下式得到：
#
# $$
# \alpha = \frac{\sqrt{2\beta}-\sqrt{\beta}}{3-2\sqrt{2}}
# -\sqrt{\frac{\gamma}{3-2\sqrt{2}}}, \qquad
# \widehat{S}_{CS}=\frac{2(e^\alpha-1)}{1+e^\alpha}.
# $$
#
# 若某日的价格变动远大于点差，$\alpha$ 可能变为负值，从而推导出负点差；此类估计会截断为零。推导和实证验证见 Corwin, S. A., and Schultz, P., "A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices", *Journal of Finance* 67(2), 719-760。

# %% [markdown]
# Roll 估计器从另一个观察出发：如果股票真实价值不变，且买卖订单随机到达，那么成交价会在买价和卖价之间交替，即**买卖价反弹**；仅由这种交替造成的相邻收益会呈负相关。要让这种反弹解释观测到的负协方差，其幅度就必须对应相应的点差。共享实现使用百分比收益，因此输出的是相对点差：
#
# $$
# r_t=\frac{P_t}{P_{t-1}}-1, \qquad
# \widehat{S}_{Roll}=2\sqrt{-\operatorname{Cov}(r_t,r_{t-1})}.
# $$
#
# 实际收益还包含真正的价格发现；在短期内，这种价格发现呈正相关，会抵消买卖价反弹的作用。如果协方差为正，平方根就没有定义，估计值会设为零；这首先说明该样本不再满足估计器的假设。Roll, R., "A Simple Implicit Measure of the Effective Bid-Ask Spread in an Efficient Market", *Journal of Finance* 39(4), 1127-1139。

# %% [markdown]
# <a id="2-a-regular-session-quote-benchmark"></a>
#
# ## 2. 常规交易时段报价基准
#
# 只有在答案可核验的场景中了解估计器的表现，才能判断它是否值得使用。NASDAQ-100 分钟线记录了每分钟收盘时的买价和卖价，因此该市场的点差是直接观测到的，而非推断得出；可以据此评估两种估计器。
#
# 要使比较有意义，必须先做好两件事。原始微观结构数据流会有意绕过数据加载器的常规交易时段筛选，因此在选择品种或汇总日期前，必须恢复 09:30–16:00 ET 交易时段；隔夜和盘前分钟的点差宽得多，否则会主导平均值。此外，成交面板与报价面板分开处理，避免因报价无效而删除分钟时，也一并丢掉形成当日最高价或最低价的有效成交。


# %%
def load_nq_microstructure() -> tuple[pl.LazyFrame, pl.LazyFrame, pl.LazyFrame]:
    """加载原始、常规交易时段和有效报价的 NASDAQ-100 分钟面板。"""
    raw = load_nasdaq100_bars(
        start_date=NQ100_START_DATE,
        end_date=NQ100_END_DATE,
        include_microstructure=True,
        lazy=True,
    ).select(
        "timestamp",
        "symbol",
        "volume",
        "close_bid_price",
        "close_ask_price",
        "high_trade_price",
        "low_trade_price",
        "first_trade_price",
        "last_trade_price",
    )
    hour = pl.col("timestamp").dt.hour()
    minute = pl.col("timestamp").dt.minute()
    regular = raw.filter(((hour > 9) | ((hour == 9) & (minute >= 30))) & (hour < 16))
    valid_quotes = (
        regular.filter(
            pl.col("close_bid_price").is_not_null()
            & pl.col("close_ask_price").is_not_null()
            & (pl.col("close_bid_price") > 0)
            & (pl.col("close_ask_price") > pl.col("close_bid_price"))
            & (pl.col("volume").fill_null(0) > 0)
        )
        .with_columns(
            midpoint=(pl.col("close_bid_price") + pl.col("close_ask_price")) / 2,
            quoted_spread=pl.col("close_ask_price") - pl.col("close_bid_price"),
        )
        .with_columns(quoted_spread_rel=pl.col("quoted_spread") / pl.col("midpoint"))
    )
    return raw, regular, valid_quotes


# %% [markdown]
# <a id="select-a-descriptive-liquid-sample"></a>
#
# ### 选择用于描述的高流动性样本
#
# 品种按整个季度的成交量排序，因此在决定窗口起点纳入哪些品种时使用了窗口末尾的信息。这里的样本仅用于描述一组高流动性大盘股，因此这种做法可以接受；但若用于回测则不合适，因为它会把事前无人能够选出的投资范围交给策略。

# %%
raw_nq_lf, regular_nq_lf, quote_nq_lf = load_nq_microstructure()

if NQ100_SYMBOLS > 0:
    top_symbols = (
        regular_nq_lf.group_by("symbol")
        .agg(pl.col("volume").sum())
        .sort("volume", descending=True)
        .head(NQ100_SYMBOLS)
        .collect()["symbol"]
        .to_list()
    )
    raw_nq_lf = raw_nq_lf.filter(pl.col("symbol").is_in(top_symbols))
    regular_nq_lf = regular_nq_lf.filter(pl.col("symbol").is_in(top_symbols))
    quote_nq_lf = quote_nq_lf.filter(pl.col("symbol").is_in(top_symbols))

# %% [markdown]
# <a id="account-for-every-minute-the-filters-remove"></a>
#
# ### 逐项统计筛选删除的分钟
#
# 上述每项筛选都会删除数据行；若不统计这些删除，基准就会在不知不觉中变成另一个基准。下表汇总到原始行数，使每项排除都可见。报价筛选会删除完全无报价、买价非正、没有成交的分钟，以及另外两种表示订单簿陈旧或交叉的情况：**锁定市场**（买价等于卖价）和**交叉市场**（买价高于卖价）。这两种报价都无法据以成交，因此都不代表真实交易成本。

# %%
raw_rows = raw_nq_lf.select(pl.len()).collect().item()
regular_rows = regular_nq_lf.select(pl.len()).collect().item()
valid_quote_rows = quote_nq_lf.select(pl.len()).collect().item()
regular_keys = regular_nq_lf.select(pl.struct("symbol", "timestamp").n_unique()).collect().item()

quote_integrity = pl.DataFrame(
    {
        "population": [
            "Selected raw minutes",
            "Outside regular session",
            "Regular-session minutes",
            "Invalid/locked/zero-volume quotes",
            "Valid quote minutes",
            "Duplicate keys",
        ],
        "rows": [
            raw_rows,
            raw_rows - regular_rows,
            regular_rows,
            regular_rows - valid_quote_rows,
            valid_quote_rows,
            regular_rows - regular_keys,
        ],
    }
)
quote_integrity

# %% [markdown]
# <a id="aggregate-trades-and-quotes-independently"></a>
#
# ### 独立汇总成交与报价
#
# 估计器使用的日线由常规交易时段内每个有成交的分钟构建。
# 当日最高价和最低价分别取最高和最低成交价，开盘价和收盘价则取首笔和末笔成交价。
# 用于评估的基准仅根据有效报价分钟构建；
# 每分钟的相对点差按该分钟的成交量加权，因此无人交易时出现的宽点差
# 不会像实际成交过的宽点差那样占据同等权重。按品种和日期合并两者，
# 即可得到同时存在日线和基准的日期。

# %%
nq_trade_daily = (
    regular_nq_lf.filter(
        pl.col("high_trade_price").is_not_null()
        & pl.col("low_trade_price").is_not_null()
        & (pl.col("low_trade_price") > 0)
    )
    .with_columns(date=pl.col("timestamp").dt.date())
    .sort(["symbol", "timestamp"])
    .group_by(["date", "symbol"])
    .agg(
        high=pl.col("high_trade_price").max(),
        low=pl.col("low_trade_price").min(),
        open=pl.col("first_trade_price").drop_nulls().first(),
        close=pl.col("last_trade_price").drop_nulls().last(),
        volume=pl.col("volume").fill_null(0).sum(),
    )
    .filter(
        pl.col("open").is_not_null()
        & pl.col("close").is_not_null()
        & (pl.col("high") > pl.col("low"))
    )
    .collect()
)

# %% tags=["results"]
nq_quote_daily = (
    quote_nq_lf.with_columns(date=pl.col("timestamp").dt.date())
    .group_by(["date", "symbol"])
    .agg(
        quoted_close_spread=(
            (pl.col("quoted_spread_rel") * pl.col("volume")).sum() / pl.col("volume").sum()
        ),
        quote_minutes=pl.len(),
    )
    .collect()
)

nq_daily = nq_trade_daily.join(nq_quote_daily, on=["date", "symbol"], how="inner").sort(
    ["symbol", "date"]
)
if nq_daily.is_empty():
    raise ValueError("No regular-session NASDAQ-100 symbol-days remain after quote validation.")

median_quote_bps = nq_daily["quoted_close_spread"].median() * 10_000
display(
    Markdown(
        f"The benchmark contains **{len(nq_daily):,} symbol-days** across "
        f"**{nq_daily['symbol'].n_unique()} symbols**. Its median volume-weighted minute-close "
        f"quoted spread is **{median_quote_bps:.1f} bps**."
    )
)

# %% [markdown]
# <a id="3-estimating-one-symbol-at-a-time"></a>
#
# ## 3. 逐品种估计
#
# 两种估计器都使用历史数据：Corwin-Schultz 将昨日区间与今日区间结合，Roll 则计算今日收益与昨日收益的相关性。若面板按品种逐个堆叠，一家公司首日之前的行可能属于另一家公司的末日；不加约束地移位会将两家公司的收益配对，滚动窗口也会跨越边界取平均。将整个表达式包装在 `over("symbol")` 中，即可在每个品种边界重新开始计算。


# %%
def estimate_spreads(df: pl.DataFrame) -> pl.DataFrame:
    """按品种分别添加 Corwin-Schultz 和 Roll 相对点差估计值。"""
    return df.sort(["symbol", "timestamp"]).with_columns(
        cs_spread=corwin_schultz_spread(pl.col("high"), pl.col("low"), window=CS_WINDOW).over(
            "symbol"
        ),
        roll_spread_est=roll_spread(pl.col("close"), window=ROLL_WINDOW).over("symbol"),
    )


# %%
nq_estimator_input = nq_daily.select(
    pl.col("date").cast(pl.Datetime).alias("timestamp"),
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quoted_close_spread",
)
nq_estimated = estimate_spreads(nq_estimator_input).filter(
    pl.col("cs_spread").is_not_null()
    & pl.col("roll_spread_est").is_not_null()
    & pl.col("quoted_close_spread").is_not_null()
)
if nq_estimated.is_empty():
    raise ValueError("The configured windows leave no matched NASDAQ-100 observations.")

nq_validation = (
    nq_estimated.group_by("symbol")
    .agg(
        quoted_bps=pl.col("quoted_close_spread").median() * 10_000,
        cs_bps=pl.col("cs_spread").median() * 10_000,
        roll_bps=pl.col("roll_spread_est").median() * 10_000,
    )
    .sort("quoted_bps")
)
if len(nq_validation) < 2:
    raise ValueError("At least two symbols are required for validation metrics.")

# %% [markdown]
# <a id="separate-getting-the-order-right-from-getting-the-level-right"></a>
#
# ### 区分排序正确与水平准确
#
# 估计器有两种彼此独立的用途，二者也可能分别失效。它可以正确地**排序**品种——点差较宽的品种估计值也更宽——这足以用于两个候选品种间的选择；也可以准确估计**水平**，回测需要先做到这一点，才能从收益中扣除该数值。以下四项指标用于区分这两种能力，均基于各品种的中位数计算，因此每个品种只计一次：
#
# - 估计值与报价点差之间的**皮尔逊相关系数 $r$**回答排序是否正确；它不受尺度影响，因此不能说明水平是否准确。
# - **平均绝对误差**表示估计值与报价点差之间的典型距离，单位为基点。
# - **偏差**是有符号误差的平均值：正值表示估计的点差比市场实际报价更宽。
# - **恒等线 $R^2$**，$1-\sum(y-\hat y)^2/\sum(y-\bar y)^2$，根据估计值与45度恒等线的吻合程度评分，而非与拟合线比较。只要估计值比基准自身均值离真实值更远，该指标就会为负，因此水平估计失效时不会被掩盖。它不是上面相关系数的平方。


# %%
def compute_validation_metrics(validation: pl.DataFrame) -> pl.DataFrame:
    """基于各品种中位数，计算两种估计器的相关性和相对恒等线的准确度。"""
    observed = validation["quoted_bps"].to_numpy()
    rows = []
    for column, estimator in (("cs_bps", "Corwin-Schultz"), ("roll_bps", "Roll")):
        estimated = validation[column].to_numpy()
        mask = np.isfinite(observed) & np.isfinite(estimated)
        y, y_hat = observed[mask], estimated[mask]
        sst = np.sum((y - y.mean()) ** 2)
        rows.append(
            {
                "estimator": estimator,
                "pearson_r": np.corrcoef(y, y_hat)[0, 1],
                "identity_r2": 1 - np.sum((y - y_hat) ** 2) / sst,
                "mae_bps": np.mean(np.abs(y - y_hat)),
                "bias_bps": np.mean(y_hat - y),
            }
        )
    return pl.DataFrame(rows)


# %% tags=["results"]
validation_metrics = compute_validation_metrics(nq_validation)
metric_rows = {row["estimator"]: row for row in validation_metrics.to_dicts()}
cs_metrics = metric_rows["Corwin-Schultz"]
roll_metrics = metric_rows["Roll"]

display(
    Markdown(
        f"The {len(nq_estimated):,} matched symbol-days reduce to one median per symbol, so all "
        f"four measures below are computed over **{len(nq_validation)} points**. Corwin-Schultz "
        f"has Pearson $r={cs_metrics['pearson_r']:.2f}$, MAE **{cs_metrics['mae_bps']:.1f} bps**, "
        f"and bias **{cs_metrics['bias_bps']:+.1f} bps**. Roll has "
        f"$r={roll_metrics['pearson_r']:.2f}$, MAE **{roll_metrics['mae_bps']:.1f} bps**, and bias "
        f"**{roll_metrics['bias_bps']:+.1f} bps**. Their identity-line $R^2$ values are "
        f"**{cs_metrics['identity_r2']:.1f}** and **{roll_metrics['identity_r2']:.1f}**. A "
        "correlation on that few points is a weak reading on its own; the level measures beside it "
        "are not, because they need no sampling argument to be interpreted."
    )
)

# %% [markdown]
# <a id="estimated-versus-quoted-spreads"></a>
#
# ### 估计点差与报价点差比较
#
# 每个品种对应一个点，纵轴为估计点差，横轴为报价点差。校准完美的估计器会让所有点都落在虚线45度线上；线上方表示估计值比市场报价更宽，下方则表示更窄。两个面板共用坐标轴范围，因此可以直观比较各估计器偏离恒等线的程度。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True, sharey=True)
plot_specs = (
    (axes[0], "cs_bps", "Corwin-Schultz", COLORS["blue"]),
    (axes[1], "roll_bps", "Roll", COLORS["amber"]),
)
limit = 1.08 * max(
    nq_validation["quoted_bps"].max(),
    nq_validation["cs_bps"].max(),
    nq_validation["roll_bps"].max(),
)

for ax, column, estimator, color in plot_specs:
    ax.scatter(
        nq_validation["quoted_bps"],
        nq_validation[column],
        color=color,
        alpha=0.75,
        s=28,
    )
    ax.plot([0, limit], [0, limit], color=COLORS["neutral"], linestyle="--", linewidth=1)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Quoted close spread (bps)")
    ax.set_ylabel("Estimated spread (bps)")
    add_message_title(
        ax,
        f"{estimator} estimate against quoted spread, one point per symbol",
        subtitle="NASDAQ-100 minute panel; the dashed line is exact agreement, both panels "
        "on the same limits",
    )

show_with_alt(
    fig,
    "Two stacked scatter panels of estimated against quoted spread, one point per symbol, on "
    "identical axes with a dashed diagonal marking exact agreement. Every quoted spread is "
    "compressed against the vertical axis, so both clouds hug the left edge and sit well above "
    "the diagonal; the Roll cloud reaches several times higher up the axis than the "
    "Corwin-Schultz one.",
)

# %% [markdown]
# 此处使用的报价点差是市场在每分钟收盘时显示的点差。它不是 **effective spread**（衡量实际成交价相对于中间价的位置），也不是 **realized spread**（衡量价格变动后流动性提供者保留的部分）。足以推动市场价格的订单支付成本会高于报价点差；挂单等待、被动成交的订单则可能支付更少。

# %% [markdown]
# <a id="4-a-frequency-aligned-cross-asset-map"></a>
#
# ## 4. 频率对齐的跨资产点差图
#
# 两种估计器按数据行计数，而非按时间计数：20行窗口在日线上约为一个月，在8小时线上则约为一周。因此比较市场前，必须先将所有面板统一到日频网格。应用任何窗口前，先将与资金费时间对齐的加密货币8小时价格柱按 UTC 日历日汇总；其他面板本身已是日频。


# %%
def keep_top_symbols(df: pl.DataFrame, symbol_col: str) -> pl.DataFrame:
    """根据完整样本，将包含成交量的面板筛选为高流动性子集。"""
    if MAX_SYMBOLS <= 0:
        return df
    top = (
        df.group_by(symbol_col)
        .agg(pl.col("volume").mean())
        .sort("volume", descending=True)
        .head(MAX_SYMBOLS)[symbol_col]
        .to_list()
    )
    return df.filter(pl.col(symbol_col).is_in(top))


# %% [markdown]
# 加密永续合约全天连续交易，因此没有可用于界定日期的收盘时段。这里使用 UTC 日历日，因为资金费价格柱已经按其对齐，且读者都能复现这一日期边界。每日开盘价取首根价格柱的开盘价，最高价取最高值，最低价取最低值，收盘价取末根价格柱的收盘价，成交量则为三根价格柱的总和。


# %%
def aggregate_crypto_daily(df: pl.DataFrame) -> pl.DataFrame:
    """将与资金费时间对齐的加密货币价格柱汇总为 UTC 日历日 OHLCV。"""
    return (
        df.with_columns(day=pl.col("timestamp").dt.date())
        .sort(["symbol", "timestamp"])
        .group_by(["symbol", "day"])
        .agg(
            open=pl.col("open").first(),
            high=pl.col("high").max(),
            low=pl.col("low").min(),
            close=pl.col("close").last(),
            volume=pl.col("volume").sum(),
        )
        .rename({"day": "timestamp"})
        .with_columns(pl.col("timestamp").cast(pl.Datetime))
        .sort(["symbol", "timestamp"])
    )


# %% [markdown]
# <a id="assemble-the-six-panels"></a>
#
# ### 组装六个面板
#
# 期货合约会到期，因此连续期货价格序列由相邻合约拼接而成，并通过乘法因子进行**回溯调整**，以避免拼接处出现跳空。两种估计器都可用于复权后的序列：Corwin-Schultz 使用最高价与最低价之比，共同乘数会相互抵消；Roll 使用百分比收益，复权的设计也会保留该收益。成交量不做复权，只用于筛选保留哪些品种。

# %%
datasets: dict[str, pl.DataFrame] = {}
datasets["ETFs"] = keep_top_symbols(load_etfs(), "symbol")

crypto_8h = keep_top_symbols(load_crypto_perps(frequency="8h"), "symbol")
datasets["Crypto Perps"] = aggregate_crypto_daily(crypto_8h)

datasets["CME Futures"] = (
    keep_top_symbols(load_cme_futures(tenors=[0]), "product")
    .rename({"session_date": "timestamp", "product": "symbol"})
    .with_columns(
        pl.col("adj_open").alias("open"),
        pl.col("adj_high").alias("high"),
        pl.col("adj_low").alias("low"),
        pl.col("adj_close").alias("close"),
    )
    .select("timestamp", "symbol", "open", "high", "low", "close", "volume")
)

# %%
fx = load_fx_pairs(frequency="daily")
if MAX_SYMBOLS > 0:
    fx_symbols = fx["symbol"].unique().sort().head(MAX_SYMBOLS).to_list()
    fx = fx.filter(pl.col("symbol").is_in(fx_symbols))
datasets["FX Pairs"] = fx

sp500 = load_sp500_daily_bars()
if "timestamp" not in sp500.columns:
    raise ValueError("S&P 500 loader must provide canonical timestamp keys.")
datasets["S&P 500 Equities"] = keep_top_symbols(sp500, "symbol").select(
    "timestamp", "symbol", "open", "high", "low", "close", "volume"
)

datasets["NASDAQ-100"] = nq_estimator_input.select(
    "timestamp", "symbol", "open", "high", "low", "close", "volume"
)

# %% [markdown]
# <a id="what-each-panel-actually-contains"></a>
#
# ### 各面板实际包含的内容
#
# 请先阅读此表，再查看后续图表。六个面板覆盖的历史区间不同，因为授权数据集和公开数据集的起止时间各不相同，且以三种不同方式筛选高流动性品种。因此，图表两行之间的水平差异部分来自样本差异；表格能帮助读者判断其可能占多大比例。

# %%
inventory_rows = []
for asset_class, panel in datasets.items():
    inventory_rows.append(
        {
            "asset_class": asset_class,
            "frequency": "daily",
            "start": str(panel["timestamp"].min())[:10],
            "end": str(panel["timestamp"].max())[:10],
            "rows": len(panel),
            "symbols": panel["symbol"].n_unique(),
            "selection": "full-sample liquid subset"
            if asset_class not in {"FX Pairs", "NASDAQ-100"}
            else ("alphabetical subset" if asset_class == "FX Pairs" else "validation subset"),
        }
    )

panel_inventory = pl.DataFrame(inventory_rows).sort("asset_class")
panel_inventory

# %% [markdown]
# <a id="estimate-symbol-level-spreads"></a>
#
# ### 估计各品种的点差
#
# 现在对每个日频面板逐个品种运行相同的两个表达式。只有 NASDAQ-100 面板包含报价可供核验；其他五个面板只能报告估计器的输出，而第3节已展示这些输出可能与实际观测点差相差多远。
#
# 两种估计器都可能返回恰好为零的结果，但原因不同：对 Corwin-Schultz 而言，窗口内波动率掩盖点差并使 $\alpha$ 变为负值；对 Roll 而言，收益协方差为正。零值并不是点差为零的估计，而表示估计器无法将点差与价格变动区分开来。我们同时记录此类结果出现的频率和估计水平，因为在大部分为零的列上取中位数，反映的是估计器的表现，而非市场状况。

# %% tags=["results"]
spread_results = []
clamp_rows = []
for asset_class, panel in datasets.items():
    estimated = estimate_spreads(panel).filter(
        pl.col("cs_spread").is_not_null() | pl.col("roll_spread_est").is_not_null()
    )
    clamp_rows.append(
        {
            "asset_class": asset_class,
            "sessions": len(estimated),
            "cs_zero_share": estimated.select((pl.col("cs_spread") == 0).mean()).item(),
            "roll_zero_share": estimated.select((pl.col("roll_spread_est") == 0).mean()).item(),
        }
    )
    spread_results.append(
        estimated.group_by("symbol")
        .agg(
            cs_bps=pl.col("cs_spread").median() * 10_000,
            roll_bps=pl.col("roll_spread_est").median() * 10_000,
        )
        .with_columns(asset_class=pl.lit(asset_class))
    )

all_spreads = pl.concat(spread_results)
clamp_summary = pl.DataFrame(clamp_rows)
spread_summary = (
    all_spreads.group_by("asset_class")
    .agg(
        symbols=pl.col("symbol").n_unique(),
        cs_median=pl.col("cs_bps").median(),
        cs_p25=pl.col("cs_bps").quantile(0.25),
        cs_p75=pl.col("cs_bps").quantile(0.75),
        roll_median=pl.col("roll_bps").median(),
    )
    .join(clamp_summary, on="asset_class")
    .sort("cs_median")
)

most_clamped = clamp_summary.sort("cs_zero_share", descending=True).row(0, named=True)
largest_cs = spread_summary.sort("cs_median", descending=True).row(0, named=True)
display(
    Markdown(
        f"The aligned map contains **{len(all_spreads)} symbol-level estimates**. The largest "
        f"median Corwin-Schultz output is **{largest_cs['asset_class']} "
        f"({largest_cs['cs_median']:.1f} bps)**. At the other end, Corwin-Schultz returns exactly "
        f"zero on **{most_clamped['cs_zero_share']:.0%}** of "
        f"**{most_clamped['asset_class']}** sessions, so that market's median is zero and says "
        "nothing about its spread."
    )
)

# %% [markdown]
# <a id="estimator-choice-changes-the-level-and-sometimes-there-is-no-level"></a>
#
# ### 估计器会改变估计水平，有时甚至无法得到水平估计
#
# 上方面板在同一批样本上展示两种估计器，并用线连接两者，使其差距一目了然。穿过 Corwin-Schultz 标记的误差线表示该市场各品种估计值的四分位距，反映市场内不同品种之间的差异，并非置信区间。
#
# 下方面板帮助解释上方面板，展示每种估计器在该市场返回零值的频率。若零值占比很高，上方的标记就不只是恰好较小的点差估计，而主要是截断到零的结果。

# %%
summary_pd = spread_summary.to_pandas()
y = np.arange(len(summary_pd))
fig, (ax, ax_zero) = plt.subplots(
    2,
    1,
    figsize=FIGSIZE["dual_v"],
    gridspec_kw={"height_ratios": [2, 1]},
)

for idx, row in summary_pd.iterrows():
    ax.hlines(
        y[idx],
        row["cs_median"],
        row["roll_median"],
        color=COLORS["silver_muted"],
        linewidth=2,
        zorder=1,
    )
    ax.errorbar(
        row["cs_median"],
        y[idx],
        xerr=[
            [max(row["cs_median"] - row["cs_p25"], 0)],
            [max(row["cs_p75"] - row["cs_median"], 0)],
        ],
        fmt="o",
        color=COLORS["blue"],
        capsize=3,
        label="Corwin-Schultz median and IQR" if idx == 0 else None,
        zorder=3,
    )
    ax.scatter(
        row["roll_median"],
        y[idx],
        marker="s",
        color=COLORS["amber"],
        label="Roll median" if idx == 0 else None,
        zorder=3,
    )

ax.set_yticks(y, summary_pd["asset_class"])
ax.set_xlim(left=0)
ax.set_xlabel("Estimated relative spread (bps)")
ax.set_ylabel("")
add_message_title(
    ax,
    "Corwin-Schultz and Roll median spread estimates by market",
    subtitle="20-session windows on daily liquid samples; lines connect paired medians",
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

bar_height = 0.38
ax_zero.barh(
    y - bar_height / 2,
    summary_pd["cs_zero_share"],
    height=bar_height,
    color=COLORS["blue"],
    label="Corwin-Schultz",
)
ax_zero.barh(
    y + bar_height / 2,
    summary_pd["roll_zero_share"],
    height=bar_height,
    color=COLORS["amber"],
    label="Roll",
)
ax_zero.set_yticks(y, summary_pd["asset_class"])
ax_zero.set_xlim(0, 1)
ax_zero.set_xlabel("Share of sessions the estimator returned zero")
add_message_title(
    ax_zero,
    "Share of sessions each estimator returned zero, by market",
    subtitle="A zero means the window's volatility hid the spread, not that the spread was zero",
)
show_with_alt(
    fig,
    "Upper panel: one row per market with a circle for the Corwin-Schultz median, a square for "
    "the Roll median, and a line joining them; Roll sits to the right on every row, sometimes "
    "by the width of the panel. Lower panel: paired horizontal bars of how often each "
    "estimator returned zero. The Corwin-Schultz bar is near the full width on the ETF and "
    "S&P 500 rows and shorter on each remaining market, while the Roll bars are all much the "
    "same length.",
)

# %% [markdown]
# <a id="5-which-configured-costs-are-even-spreads"></a>
#
# ## 5. 哪些已配置成本确实属于点差
#
# 本 notebook 估计的点差是一个数值：价格的一定比例，适用于一次完整往返交易。九个案例研究都记录了成本假设，但几乎没有一个直接记录这一数值。有些记录的是需在点差之外另行支付的费用；有些记录的是已包含点差、佣金和价格冲击的全包成本；还有些记录的是每股美元金额或每份合约的跳动数，只有给定价格后才能将其换算为比例。
#
# 下方分类器根据各案例研究 `costs:` 区块中实际存在的键判断每一行，因此配置发生变化时，表格也会随之更新，而不会变成过时内容。


# %%
def classify_cost_units(costs: dict) -> tuple[str, bool, str]:
    """返回成本区块声明的计量单位、其是否为基点计价的点差，以及缺少的信息。"""
    if "spread_bps" in costs:
        return (
            "spread in bps, as a range per pair class",
            False,
            "one rate per pair, and whether the range is a half or a full spread",
        )
    if "fee_schedule" in costs:
        return (
            "exchange fee in bps per side",
            False,
            "a spread; the configured figure is a fee charged on top of one",
        )
    if "round_trip_cost_bps" in costs:
        return (
            "all-in round trip in bps",
            False,
            "the spread's share of an all-in figure that also holds commission and impact",
        )
    if "per_leg_cost_bps_range" in costs:
        return (
            "all-in cost per leg in bps, as a range",
            False,
            "the spread's share of the range, and a point inside it",
        )
    if costs.get("model") == "per_share_plus_spread":
        return (
            "USD per share commission plus a USD half spread",
            False,
            "the share price, to turn dollars into a fraction of it",
        )
    if "commission_per_contract" in costs:
        return (
            "USD per contract plus a spread counted in ticks",
            False,
            "each product's tick size and price, to turn ticks into a fraction",
        )
    if isinstance(costs.get("components"), dict):
        return (
            "percent of option premium, bps of hedge notional, and per-contract fees",
            False,
            "a single cost base; the components are quoted against three different ones",
        )
    return ("unrecognized", False, "a rule for this schema")


# %%
case_studies = [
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

cost_rows = []
for case_study in case_studies:
    setup_path = get_case_study_source_dir(case_study) / "config" / "setup.yaml"
    if not setup_path.exists():
        raise FileNotFoundError(f"Missing required setup: {case_study}")
    costs = yaml.safe_load(setup_path.read_text()).get("costs", {})
    if not costs:
        raise ValueError(f"Missing costs configuration: {case_study}")
    native_unit, is_spread_bps, missing = classify_cost_units(costs)
    cost_rows.append(
        {
            "case_study": case_study,
            "native_representation": native_unit,
            "is_full_spread_bps": "Yes" if is_spread_bps else "No",
            "still_needed": missing,
        }
    )

cost_inventory = pl.DataFrame(cost_rows)
unrecognized = cost_inventory.filter(pl.col("native_representation") == "unrecognized")
if not unrecognized.is_empty():
    raise ValueError(f"Unclassified cost schemas: {unrecognized['case_study'].to_list()}")
cost_inventory

# %% tags=["results"]
comparable_count = cost_inventory.filter(pl.col("is_full_spread_bps") == "Yes").height
display(
    Markdown(
        f"All **{len(cost_inventory)}** configurations were read and classified, and "
        f"**{comparable_count}** of them state a full spread in basis points. Each row's "
        "`still_needed` column names what would have to be supplied before that case study's cost "
        "assumption and this notebook's estimate could be placed on the same axis."
    )
)

# %% [markdown]
# <a id="6-does-the-estimate-move-with-market-stress"></a>
#
# ## 6. 估计值是否随市场压力变化
#
# 将成本假设固定为一个数值，会把平静日和危机日一视同仁；第18.3节讨论的正是这一问题。VIX 是市场对未来一个月 S&P 500 波动率的预期，根据期权价格计算，并以年化百分点报价。
# - 它是衡量市场压力的标准指标，因此是最自然的条件变量。
#
# 下方四种市场状态按 VIX 全历史数据的四分位数划分，因此边界使用了包括未来在内的所有观测值。这适用于描述已经发生的情况；但对于需要在某一天判断自己所处状态的策略而言，这会造成前视偏差。
#
# 阅读本节时需注意：Corwin-Schultz 使用最高价与最低价区间，而价格波动越大，该区间本身也会越宽。因此，后续观察到的部分变化可能只是估计器对波动率作出的反应，并不能证明点差本身扩大。第3节中的基准数据可用于判断这一点，但它只覆盖一个市场的一个季度。

# %%
vix = (
    load_macro(series=["vixcls"])
    .select(
        pl.col("timestamp").cast(pl.Date),
        pl.col("vixcls").alias("vix"),
    )
    .filter(pl.col("vix").is_not_null())
    .sort("timestamp")
)
vix_q = tuple(vix["vix"].quantile(q) for q in (0.25, 0.50, 0.75))

etf_with_spreads = estimate_spreads(datasets["ETFs"]).filter(pl.col("cs_spread").is_not_null())
etf_vix = (
    etf_with_spreads.join(
        vix,
        left_on=pl.col("timestamp").cast(pl.Date),
        right_on="timestamp",
        how="inner",
    )
    .with_columns(cs_bps=pl.col("cs_spread") * 10_000)
    .with_columns(
        vix_regime=pl.when(pl.col("vix") < vix_q[0])
        .then(pl.lit("Q1 (Low)"))
        .when(pl.col("vix") < vix_q[1])
        .then(pl.lit("Q2"))
        .when(pl.col("vix") < vix_q[2])
        .then(pl.lit("Q3"))
        .otherwise(pl.lit("Q4 (High)"))
    )
)

# %% tags=["results"]
regime_order = {"Q1 (Low)": 1, "Q2": 2, "Q3": 3, "Q4 (High)": 4}
regime_summary = (
    etf_vix.group_by("vix_regime")
    .agg(
        mean_bps=pl.col("cs_bps").mean(),
        positive_share=(pl.col("cs_bps") > 0).mean(),
        mean_when_positive_bps=pl.col("cs_bps").filter(pl.col("cs_bps") > 0).mean(),
        observations=pl.len(),
    )
    .with_columns(order=pl.col("vix_regime").replace_strict(regime_order))
    .sort("order")
)

low_regime = regime_summary.filter(pl.col("vix_regime") == "Q1 (Low)")
high_regime = regime_summary.filter(pl.col("vix_regime") == "Q4 (High)")
low_mean, high_mean = low_regime["mean_bps"].item(), high_regime["mean_bps"].item()
low_share, high_share = (
    low_regime["positive_share"].item(),
    high_regime["positive_share"].item(),
)
low_level, high_level = (
    low_regime["mean_when_positive_bps"].item(),
    high_regime["mean_when_positive_bps"].item(),
)
display(
    Markdown(
        f"The full-sample VIX boundaries are **{vix_q[0]:.1f}**, **{vix_q[1]:.1f}**, and "
        f"**{vix_q[2]:.1f}**. Mean ETF Corwin-Schultz output moves from **{low_mean:.2f} bps** "
        f"in the calmest quartile to **{high_mean:.2f} bps** in the most stressed. That rise is "
        "not the estimator producing an answer more often: it returns a positive estimate on "
        f"**{low_share:.1%}** of calm-quartile sessions and **{high_share:.1%}** of stressed "
        "ones, which is essentially the same rate. What changes is the size of the estimate on "
        f"the sessions that produce one, from **{low_level:.1f} bps** to **{high_level:.1f} bps**."
    )
)

# %% [markdown]
# <a id="the-level-rises-how-often-an-estimate-appears-does-not"></a>
#
# ### 估计水平上升，但估计值出现频率不变
#
# 对所有交易时段取平均，会混合两种不同因素：估计器产生非零估计的频率，以及产生估计时的数值大小。将两者分开后，才能判断均值上升由哪一项造成；其中只有一项与点差有关。非零估计频率上升，说明更多日期的波动率不再将点差掩盖在最高价与最低价区间内；估计水平上升，则说明在估计器能够读出点差时，它测得的点差更宽。

# %%
regime_pd = regime_summary.to_pandas()
x = np.arange(len(regime_pd))
fig, (ax_rate, ax_level) = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

ax_rate.bar(x, regime_pd["positive_share"], color=COLORS["blue"])
ax_rate.set_ylabel("Share of sessions with an estimate")
ax_rate.set_ylim(bottom=0)
add_message_title(
    ax_rate,
    "Share of sessions with a positive estimate, by VIX quartile",
    subtitle="A session with no estimate is one where volatility swamped the high-low range",
)

ax_level.bar(x, regime_pd["mean_when_positive_bps"], color=COLORS["amber"])
ax_level.set_xticks(x, regime_pd["vix_regime"])
ax_level.set_ylim(bottom=0)
ax_level.set_xlabel("Full-sample VIX quartile")
ax_level.set_ylabel("Mean estimate when positive (bps)")
add_message_title(
    ax_level,
    "Mean estimate on the sessions that produce one, by VIX quartile",
    subtitle="ETF daily panel; quartile boundaries set on the whole VIX history",
)
show_with_alt(
    fig,
    "Two stacked bar panels across the four VIX quartiles. The upper panel, the share of "
    "sessions on which Corwin-Schultz returns a positive estimate, stays inside a narrow band "
    "with no trend across the quartiles - its shortest bar is the second quartile, not the "
    "calmest. The lower panel, the mean estimate on those sessions, climbs from one quartile "
    "to the next and more than doubles between the calmest and the most stressed.",
)

# %% [markdown]
# <a id="keep-vix-and-spread-estimates-on-separate-axes"></a>
#
# ### 将 VIX 与点差估计分轴展示
#
# 两条序列使用共享时间轴上下分面绘制，而不是放在同一图框的两个纵轴上。双纵轴可以通过调整尺度让任意两条序列看起来同步变化；上下分面则让读者自行判断时间上的对应关系。

# %%
etf_ts = (
    etf_vix.group_by(pl.col("timestamp").cast(pl.Date).alias("timestamp"))
    .agg(mean_spread_bps=pl.col("cs_bps").mean())
    .sort("timestamp")
    .join(vix, on="timestamp", how="inner")
)
etf_ts_pd = etf_ts.to_pandas()
daily_association = etf_ts.select(pl.corr("mean_spread_bps", "vix")).item()

fig, (ax_spread, ax_vix) = plt.subplots(
    2,
    1,
    figsize=FIGSIZE["dual_v"],
    sharex=True,
    gridspec_kw={"height_ratios": [2, 1]},
)
ax_spread.plot(
    etf_ts_pd["timestamp"],
    etf_ts_pd["mean_spread_bps"],
    color=COLORS["blue"],
    linewidth=1,
)
ax_spread.set_ylabel("Mean CS estimate (bps)")
add_message_title(
    ax_spread,
    "Daily mean Corwin-Schultz estimate and the VIX, ETF panel",
    subtitle="Cross-sectional mean across the ETF panel, one point per session",
)

ax_vix.plot(etf_ts_pd["timestamp"], etf_ts_pd["vix"], color=COLORS["amber"], linewidth=1)
ax_vix.set_ylabel("VIX (index points)")
ax_vix.set_xlabel("Date")
ax_vix.xaxis.set_major_locator(mdates.YearLocator(3))
ax_vix.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
show_with_alt(
    fig,
    "Two stacked time series over the ETF sample: the daily cross-sectional mean Corwin-Schultz "
    "estimate above, the VIX below, on a shared date axis. Both are quiet for long stretches "
    "and become active in the same episodes, though each series has its tallest spike in a "
    "different year.",
)

# %% tags=["results"]
cs_lead = spread_summary.sort("cs_median", descending=True).row(0, named=True)
display(
    Markdown(
        f"Corwin-Schultz reads **{cs_metrics['bias_bps']:+.1f} bps** and Roll "
        f"**{roll_metrics['bias_bps']:+.1f} bps** against the quoted benchmark. Across the six "
        f"aligned panels, **{cs_lead['asset_class']}** carries the largest median Corwin-Schultz "
        f"output at **{cs_lead['cs_median']:.1f} bps**, while on "
        f"**{most_clamped['asset_class']}** the same estimator returns zero on "
        f"**{most_clamped['cs_zero_share']:.0%}** of sessions. Over the ETF panel the estimate "
        f"appears about as often in stressed states as in calm ones (**{high_share:.1%}** against "
        f"**{low_share:.1%}** of sessions) and is more than twice as large when it does, "
        f"**{high_level:.1f} bps** against **{low_level:.1f} bps**. Of the nine case-study "
        f"configurations, **{comparable_count}** state a full spread in basis points."
    )
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **先在答案可观测的市场检验估计器，再相信它在不可观测市场上的结果。** 本 notebook 对每个市场都运行相同的两行代码，但只有一个市场能验证输出是否接近真实点差。应先建立这一检验，再根据检验结果决定其余估计值有多大参考价值。
#
# 2. **排序能力和水平准确度应分开评分，因为二者可能分别失效。** 一个估计器可以有用地排列品种，但估计水平仍可能相差一个数量级；这对两个候选品种之间的选择或许够用，但若回测要从收益中扣除该数值，这种误差就无法接受。相关系数不会揭示这一问题，而相对于45度线的误差可以。
#
# 3. **先弄清估计器的假设，再检查数据是否满足该假设。** Roll 假设买卖价反弹是收益自相关的主要来源。但在高流动性大盘股的日频数据中，真实的价格发现效应会压过它；估计器因此退化，正如其推导所预示的那样。
#
# 4. **比较面板前先将它们对齐到共同网格。** 两种估计器都按行数而非时间计数，因此8小时线上的20行窗口与日线上的20行含义不同。应先汇总，再进行估计。
#
# 5. **比较两个成本数值前，先确认它们属于同一类量。** 费用、全包成本、每股佣金和点差是四种不同的量；即使单位不匹配，把它们放到同一坐标轴上的运算也可能照样执行，而不会报错。
#
# 6. **对估计结果取平均前，先检查估计器有多常返回空值。** 两种估计器在假设失效时都会将结果截断为零；若某列大多为零，其中位数看起来像是点差很窄，实际却表示估计器无法给出有效结果。这里两个股票面板中的零值比例都很高，使中位数失去意义。
#
# 7. **让成本假设随市场状态变化，并先分解这种条件关系再作判断。** 对所有交易时段取平均，会混淆有效测量出现的频率和测量值的大小。此处分开两者后可见，波动率上升时变化完全体现在估计水平上；只有这一部分与点差有关。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 验证仅覆盖一个市场、一个季度中的12个品种。因此结论只适用于高流动性美国大盘股的水平校准，不能推广到更广范围。
# - 基准是每分钟收盘时的报价点差，既不是交易实际支付的有效点差，也不是流动性提供者最终保留的实现点差。
# - 六个面板覆盖的历史区间不同，且用三种不同方式筛选高流动性品种；因此它们之间的水平差异有一部分来自样本不同。
# - VIX 四分位边界使用了全历史数据，因此划分的状态只是对已发生情况的描述，并非策略在当时能够知道的信息。
# - Corwin-Schultz 使用最高价与最低价区间，而该区间本身会随波动率增大。第6节中的波动率条件分析无法将这一点与点差真实扩大区分开来。
# - 在 ETF 和 S&P 500 面板中，Corwin-Schultz 在大多数交易时段的估计值都为零，因此跨资产图中的这两行展示的是截断结果，而非有效水平。图表记录了零值占比，但不会修复这一问题。
#
# **下一步：**`03_market_impact_calibration` 将估计点差未覆盖的价格冲击部分；这一部分会随订单规模增长。
#
# **书中对应内容：**第18章第18.3节。
