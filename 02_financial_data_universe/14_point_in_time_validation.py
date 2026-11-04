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
# <a id="point-in-time-pit-data-validation"></a>
#
# # Point-in-Time（PIT）数据验证
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 研究目的
# 使用真实 ETF 与宏观经济数据，说明避免回测前视偏差所需的实务检查。分析贯穿三条主线：
# 特征时间与决策时间对齐；基于相关系数识别明显特征泄漏的启发式方法；以及通过 FRED
# provider 获取宏观数据双时态 vintage 视图。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 区分*事件时间*（事情发生的时间）与*认知时间*（我们获知事情的时间），并理解宏观数据发布的双时态坐标轴。
# - 说明居中移动平均为何会泄漏未来信息，以及为何“水平值与收益相关性”启发式方法无法检测这种泄漏。
# - 构建修正后的尺度不变启发式方法（比较特征收益与未来收益），使其能够识别 `close.pct_change(-1)` 这类特征。
# - 通过测量判断宏观面板时间戳的含义，并量化时间戳代表统计期时，对其向前填充会造成什么影响。
# - 使用 FRED 的 `vintage_date` 查询 GDP 数据，观察初值与修订值之间的差异。
#
# <a id="book-reference"></a>
#
# ## 对应章节
# 第 2 章 §2.3 数据质量框架中的时点正确性与双时态数据。下图对应 §2.3 插图。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - `ML4T_DATA_PATH` 下已生成 ETF Parquet 文件。
# - `ML4T_DATA_PATH` 下已生成宏观 Parquet（FRED 快照），或可通过 `data.load_macro` 加载。
# - 实时 vintage 查询需要设置 `FRED_API_KEY` 环境变量；它位于最后一节，因此此前的内容无需密钥即可运行。
#   可在 https://fred.stlouisfed.org/docs/api/api_key.html 免费申请密钥。

# %%
"""时点正确性数据验证。"""

import os
from datetime import datetime

import plotly.graph_objects as go
import polars as pl
from ml4t.data.providers import FREDProvider

from data import load_etfs, load_macro
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 已声明参数
#
# 若相关系数高于 `LEAK_THRESHOLD`，倒数第二节中的验证器就会将该特征判定为存在泄漏。该阈值在此处声明，而非
# 写入类内部，以确保读者看到的数值与检查实际使用的数值一致；第 4 节会打印该阈值需要区分的实测相关系数。
#
# `MONTHLY_RELEASE_LAG_DAYS` 和 `QUARTERLY_RELEASE_LAG_DAYS` 表示统计期结束后首次估计值发布所需的天数。它们是
# 用于近似真实发布日历的整数：美国就业和失业数据在参考月份之后的第一个星期五发布，CPI 在次月中旬发布，GDP
# 初值则在季度结束约四周后发布。生产系统应读取实际日历；这里的两个参数用于直观展示校正幅度。

# %% tags=["parameters"]
DEMO_SYMBOL = "SPY"
MA_WINDOW = 5  # 演示泄漏时使用的窗口
MA_WINDOW_LONG = 20  # 绘图使用的窗口
PLOT_TAIL_DAYS = 120
LEAK_THRESHOLD = 0.30  # 相关系数绝对值超过此值时，验证器会标记该特征
MAX_GAP_DAYS = 5
EXECUTION_LAG_ROWS = 1  # 日收盘信号与成交之间的交易日数

MONTHLY_RELEASE_LAG_DAYS = 7
QUARTERLY_RELEASE_LAG_DAYS = 30
MACRO_DEMO_SERIES = "unrate"

# %% [markdown]
# <a id="1-load-real-market-data"></a>
#
# ## 1. 读取真实市场数据
#
# 下方所有示例都以一个 ETF 的日频 bar 为依据。

# %%
spy = load_etfs().filter(pl.col("symbol") == DEMO_SYMBOL).sort("timestamp")
print(f"{DEMO_SYMBOL}: {len(spy):,} rows; {spy['timestamp'].min()} to {spy['timestamp'].max()}")
spy.head()

# %% [markdown]
# <a id="2-lookahead-bias-a-visual-demonstration"></a>
#
# ## 2. 前视偏差：图形示例
#
# 在时点 $T$ 计算、窗口宽度为 $w$ 的后向移动平均使用区间 $[T - w + 1,\ T]$，这正是实盘系统能够计算的内容。
# *居中*移动平均则将相同窗口向前滑动，使 $T$ 位于窗口中部附近，因此会使用一部分 $T$ 之后的数据。
#
# 具体会使用多少未来数据，取决于程序库的居中规则，以及窗口宽度是奇数还是偶数；因此下一个单元会直接测量，而
# 不作假设：对线性递增序列计算居中平均，输出值会揭示生成它的窗口位置。


# %%
def centered_window_offsets(width: int) -> tuple[int, int]:
    """返回宽度为 `width` 的居中窗口相对于 T 的首尾偏移量。

    对线性递增序列取平均会得到对应窗口的中点，因此单个输出值就能精确确定窗口位置。
    """
    ramp = pl.DataFrame({"x": [float(i) for i in range(4 * width)]}).with_columns(
        pl.col("x").rolling_mean(window_size=width, center=True).alias("centered")
    )
    row = next(i for i, v in enumerate(ramp["centered"]) if v is not None)
    # 线性递增序列的均值就是窗口中点，因此可据此还原窗口的首个输入。
    first_input = ramp["centered"][row] - (width - 1) / 2
    return int(first_input - row), int(first_input + width - 1 - row)


for _w in (MA_WINDOW, MA_WINDOW_LONG):
    _lo, _hi = centered_window_offsets(_w)
    print(
        f"Centered window of width {_w:>2}: [T{_lo:+d}, T{_hi:+d}], "
        f"{_hi} of {_w} inputs are in the future"
    )

# %%
spy_ma = (
    spy.with_columns(
        pl.col("close").rolling_mean(window_size=MA_WINDOW_LONG).alias("ma_trailing"),
        pl.col("close").rolling_mean(window_size=MA_WINDOW_LONG, center=True).alias("ma_centered"),
    )
    .drop_nulls()
    .tail(PLOT_TAIL_DAYS)
)

_tracking = spy_ma.select(
    (pl.col("close") - pl.col("ma_trailing")).abs().mean().alias("trailing"),
    (pl.col("close") - pl.col("ma_centered")).abs().mean().alias("centered"),
)
print(
    f"Mean absolute distance from the close over the plotted window: "
    f"trailing {_tracking['trailing'][0]:.2f}, centered {_tracking['centered'][0]:.2f}"
)

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=spy_ma["timestamp"].to_list(),
        y=spy_ma["close"].to_list(),
        name="SPY close",
        line=dict(color=COLORS["blue"], width=1),
    )
)
fig.add_trace(
    go.Scatter(
        x=spy_ma["timestamp"].to_list(),
        y=spy_ma["ma_trailing"].to_list(),
        name=f"{MA_WINDOW_LONG}d trailing MA",
        line=dict(color=COLORS["slate"], width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=spy_ma["timestamp"].to_list(),
        y=spy_ma["ma_centered"].to_list(),
        name=f"{MA_WINDOW_LONG}d centered MA",
        line=dict(color=COLORS["copper"], width=2, dash="dash"),
    )
)
fig.update_layout(
    title=f"{DEMO_SYMBOL} close with trailing and centered moving averages",
    xaxis_title="Date",
    yaxis_title=f"{DEMO_SYMBOL} price",
    height=420,
)
show_plotly_with_alt(
    fig,
    "A price line rising across about six months, with two moving averages drawn over it. "
    "The solid trailing average runs below the price and turns after each move in it. The "
    "dashed centered average runs above the trailing one for the whole window, shifted "
    "left relative to it, and tracks the middle of the price's oscillation rather than "
    "lagging behind it.",
)

# %% [markdown]
# 居中平均值比后向平均值更接近收盘价，上方已打印两者的平均距离；它也在价格转向时同步转向，而非滞后转向。这两点
# 都来自同一原因：其输入价格有一半当时尚未产生。实盘系统无法生成这条曲线，因此使用它的回测会报告策略不可能具备
# 的能力。
#
# 对两个窗口的测量显示，未来数据占比不会随着窗口变宽而减少：它会接近一半，并随窗口宽度的奇偶性略有波动，而非
# 逐渐下降。泄漏距离则会增加，约等于窗口宽度的一半。因此，较长的居中平均并非更轻微的违规，而是会将信息泄漏到
# 更远的未来。
#
# 还有第二个迹象，而且实际中通常最先被发现。最近几行的居中平均值尚未生成，因为还在等待未来输入；因此上方的
# `drop_nulls` 会静默地让绘图序列早于数据终点结束。今天尚无法计算的特征，实盘系统也无法据此交易；在运行任何
# 相关性检验之前，这段缺失的尾部就已可见。

# %% [markdown]
# <a id="3-why-the-naive-correlation-heuristic-fails"></a>
#
# ## 3. 朴素相关性启发式方法为何失效
#
# 一种直观的泄漏检验方法是计算特征*水平值*与下一期*收益*之间的相关性。但它并不奏效，原因说清楚后并不复杂：
# 价格水平主要由序列数年累积的漂移决定，而次日收益则是在该漂移附近、均值接近零的噪声。这里比较的是缓慢趋势
# 与快速波动，因此无论特征是否包含明日价格，相关系数都可能接近零。下一个单元会评估三个特征，其中一个直接使用
# 明日收盘价。


# %%
def naive_leakage_corr(df: pl.DataFrame, feature: str, price: str = "close") -> float:
    """计算水平型特征与下一期价格收益率之间的相关系数。

    复现一种教材中常见的警示性启发方法。它看似能够识别前视信息，但由于比较的尺度不一致，实际很少奏效。
    """
    enriched = df.with_columns(
        (pl.col(price).shift(-1) / pl.col(price) - 1).alias("next_ret")
    ).drop_nulls([feature, "next_ret"])
    return float(enriched.select(pl.corr(feature, "next_ret")).item())


# %%
naive_features = spy.with_columns(
    pl.col("close").rolling_mean(window_size=MA_WINDOW).alias("ma_trailing"),
    pl.col("close").rolling_mean(window_size=MA_WINDOW, center=True).alias("ma_centered"),
    pl.col("close").shift(-1).alias("tomorrow_close"),
).drop_nulls()

LEAKAGE_FEATURES = ["ma_trailing", "ma_centered", "tomorrow_close"]

naive_results = pl.DataFrame(
    [
        {"feature": f, "naive_corr_with_next_return": naive_leakage_corr(naive_features, f)}
        for f in LEAKAGE_FEATURES
    ]
)
naive_results

# %% [markdown]
# 三个特征的得分都接近零，包括那个*就是*明日价格的特征。该检验无法区分干净特征与泄漏特征，因此特征矩阵即使
# 通过检验，也不能说明其本身没有问题。
#
# 检验需要比较同一类型的量。将特征转换为其自身的逐期收益即可做到这一点，下节会构建这种方法。

# %% [markdown]
# <a id="4-a-correct-scale-invariant-leakage-test"></a>
#
# ## 4. 正确的尺度不变泄漏检查
#
# 将任一特征转换为自身的逐期收益，再与下一期价格收益计算相关性。若特征由 $\mathrm{close}_{T+k}$ 构造，
# 现在就能暴露出来：当 $k \ge 1$ 时，该特征在 $T$ 时点的收益*就是*未来第 $k$ 期的价格收益，因此相关系数趋近于 1。


# %%
def leakage_corr_scale_invariant(df: pl.DataFrame, feature: str, price: str = "close") -> float:
    """计算特征自身收益与下一期价格收益率的相关系数。

    该方法最适合价格一类的水平型序列。对于收益率型特征，`pct_change` 在接近 0 时不稳定，
    调用方应直接传入原始收益率进行相关分析。
    """
    enriched = (
        df.with_columns(
            pl.col(feature).pct_change().alias("feat_ret"),
            (pl.col(price).shift(-1) / pl.col(price) - 1).alias("next_ret"),
        )
        .drop_nulls(["feat_ret", "next_ret"])
        .filter(pl.col("feat_ret").is_finite() & pl.col("next_ret").is_finite())
    )
    if enriched.is_empty():
        return float("nan")
    return float(enriched.select(pl.corr("feat_ret", "next_ret")).item())


# %%
fixed_results = pl.DataFrame(
    [
        {
            "feature": f,
            "scale_invariant_corr": leakage_corr_scale_invariant(naive_features, f),
        }
        for f in LEAKAGE_FEATURES
    ]
)
fixed_results

# %% [markdown]
# 现在这三个特征可以区分开来：后向平均值仍然较低，居中平均值因其部分窗口位于未来而升高，`tomorrow_close` 则
# 因为就是次日价格而接近 1。
#
# 三者之间在数值尺度中部存在一个间隔，Notebook 后续部分会将验证阈值设在此处。这个间隔使阈值检验成为可能：
# 如果干净特征和泄漏特征的数值十分接近，就只能选择一个能产生已知答案的截断点；这不是真正的检测器。

# %% [markdown]
# <a id="5-signal-to-trade-lag-trading-days-not-calendar-days"></a>
#
# ## 5. 信号到交易的时滞：按交易日而非自然日
#
# 根据 $T$ 日收盘价计算的信号，最早只能在 $T+1$ 日开盘时执行。偏移必须按*行*而非自然日进行，因为周五收盘后
# 下一个可交易时点是周一开盘，而单纯的日期运算无法知道哪些周一是假日。按行移动时间戳列，就能继承数据本身的交易日历。


# %%
def validate_signal_trade_lag(signals: pl.DataFrame, execution_lag: int = 1) -> pl.DataFrame:
    """为每个信号标记向后 `execution_lag` 行的最早可交易日期。"""
    return signals.sort("timestamp").with_columns(
        pl.col("timestamp").alias("signal_date"),
        pl.col("timestamp").shift(-execution_lag).alias("earliest_execution"),
    )


# %%
spy_with_signal = spy.with_columns(
    (pl.col("close") / pl.col("close").shift(MA_WINDOW) - 1).alias("momentum_signal")
)
_lagged = validate_signal_trade_lag(spy_with_signal, execution_lag=EXECUTION_LAG_ROWS)
_calendar_gap = _lagged.select(
    (pl.col("earliest_execution") - pl.col("signal_date")).dt.total_days().alias("days")
).drop_nulls()
print(
    f"Calendar days between a signal and its earliest execution: "
    f"{_calendar_gap['days'].min()} to {_calendar_gap['days'].max()}, "
    f"for a lag of {EXECUTION_LAG_ROWS} trading day(s)"
)
print(_calendar_gap.group_by("days").len().sort("days"))
_lagged.select(
    ["timestamp", "close", "momentum_signal", "signal_date", "earliest_execution"]
).drop_nulls().head(8)

# %% [markdown]
# <a id="6-what-the-macro-panels-timestamps-mean"></a>
#
# ## 6. 宏观面板时间戳的含义
#
# 不同宏观序列的发布频率不同，而面板将它们并排存储在同一日频网格上，因此每列都必须在自身发布间隔之间向前填充。
# 通常建议向前填充而绝不向后填充；这一建议正确，但还不够：只有当时间戳代表数据*发布日期*时，向前填充才安全。
# 如果时间戳代表数据*描述的统计期*，从该日期开始向前填充，就会让回测提前数周获得统计机构之外尚无人知晓的数据。
#
# 该面板采用哪种时间戳惯例，是一个关于文件本身的问题，接下来的单元会进行检查。

# %%
macro = load_macro()
macro = macro.rename({col: col.lower() for col in macro.columns})

date_col = "timestamp" if "timestamp" in macro.columns else "date"
_series_cols = [c for c in macro.columns if c != date_col]

freshness = (
    pl.DataFrame(
        {
            "series": _series_cols,
            "nulls": [macro[c].null_count() for c in _series_cols],
            "value_changes": [
                macro.select((pl.col(c) != pl.col(c).shift(1)).sum()).item() for c in _series_cols
            ],
        }
    )
    .with_columns(
        (pl.col("value_changes") / (macro.height / 365.25)).round(1).alias("changes_per_year")
    )
    .sort("changes_per_year")
)
print(f"Macro panel: {macro.height:,} rows, {macro[date_col].min()} to {macro[date_col].max()}")
print(f"Distinct dates: {macro[date_col].n_unique():,} (a row per calendar day, weekends included)")
freshness

# %% [markdown]
# 目前已经可以看出两点。所有列都完整无空值，因此无需再向前填充，因为面板本身已经预先填充。根据数值变化次数，
# 无需预先声明频率就能将各列归入不同频率，从每年变化几次到每个工作日变化一次不等。
#
# 时间戳采用哪种惯例，可以根据数值*何时*变化来判断。

# %%
_change_day = (
    pl.concat(
        [
            macro.select(
                pl.lit(c).alias("series"),
                pl.col(date_col).dt.day().alias("day_of_month"),
            ).filter(
                macro.select((pl.col(c) != pl.col(c).shift(1)).alias("x"))["x"]
                & macro.select(pl.col(c).shift(1).is_not_null().alias("y"))["y"]
            )
            for c in _series_cols
        ]
    )
    .group_by("series", "day_of_month")
    .len()
)
_first_of_month = (
    _change_day.group_by("series")
    .agg(
        pl.col("len").sum().alias("changes"),
        pl.col("len").filter(pl.col("day_of_month") == 1).sum().alias("on_the_first"),
    )
    .with_columns((pl.col("on_the_first") / pl.col("changes")).alias("share_on_the_first"))
    .sort("share_on_the_first", descending=True)
)
print("Share of each series' value changes that land on the first of a month:")
_first_of_month

# %% [markdown]
# 低频序列每次都在月初变化。这不是发布时间日历：没有统计机构会在每个月的第一天发布数据，也不会在季度首日发布
# 该季度的统计结果。这是统计期时间戳。FRED 用所描述月份的第一天标注月度观测，用季度第一天标注季度观测，随后
# 面板从该时间戳开始向前填充每个值。
#
# 因此，面板从当月第一天起就能读取该月失业率，但此时该月尚未结束，更不用说数据还未完成调查和发布。面板中现有的
# 向前填充不符合时点正确性要求；再添加一次向前填充也不会改变任何内容，因为已经没有需要填充的空值。

# %%
_period_days = {"monthly": 31, "quarterly": 92}


def stamp_to_availability(frame: pl.DataFrame, column: str, cadence: str) -> pl.DataFrame:
    """将以统计期标注的序列移至其初值最早可被读取的日期。

    时间戳是统计期第一天，因此统计期约在一个统计期长度后结束；初值则在此基础上再加上已声明的发布滞后时间。
    """
    lag_days = _period_days[cadence] + (
        MONTHLY_RELEASE_LAG_DAYS if cadence == "monthly" else QUARTERLY_RELEASE_LAG_DAYS
    )
    return frame.select(
        (pl.col(date_col) + pl.duration(days=lag_days)).alias("available_from"),
        pl.col(column).alias(f"{column}_pit"),
    )


_demo = macro.select(date_col, MACRO_DEMO_SERIES)
_pit = stamp_to_availability(_demo, MACRO_DEMO_SERIES, "monthly")
_joined = (
    _demo.join(_pit, left_on=date_col, right_on="available_from", how="left")
    .with_columns(pl.col(f"{MACRO_DEMO_SERIES}_pit").forward_fill())
    .drop_nulls()
)
_differs = _joined.filter(pl.col(MACRO_DEMO_SERIES) != pl.col(f"{MACRO_DEMO_SERIES}_pit"))

print(
    f"Rows where the panel's {MACRO_DEMO_SERIES} and the release-lagged version disagree: "
    f"{_differs.height:,} of {_joined.height:,} "
    f"({100 * _differs.height / _joined.height:.0f}%)"
)
print(
    "Largest disagreement: "
    f"{(_differs[MACRO_DEMO_SERIES] - _differs[f'{MACRO_DEMO_SERIES}_pit']).abs().max():.1f} "
    "percentage points"
)
_joined.filter(pl.col(date_col).dt.year() == 2020).head(12)

# %% [markdown]
# 两列数据在四分之三的日期不一致；最大差异甚至超过该序列在一个普通十年中的全部波动范围。2020 年失业率在两个月
# 内变化超过 10 个百分点，而面板中的列提前数周就记录了这一变化，早于数据实际发布时间。
#
# 此处使用的滞后天数是对发布时间日历的整数近似，因此校正后的列本身还不能用于生产环境。该分析能说明偏差的方向
# 和幅度：在大多数日期，未校正列都提前给出数据；而恰恰在数据最重要的时候，提前幅度最大。直接基于该面板构造的
# 宏观特征，会在衰退公布之前就“知道”衰退发生。
#
# 一般规则，也是本 Notebook 存在的原因：**时间戳是在声明某项信息何时可知，而文件很少说明它采用了哪种声明。**
# 应通过测量确定口径，并将结果记录在加载器所在的位置。

# <a id="7-pit-validator-walkthrough"></a>
#
# ## 7. PIT 验证器示例
#
# 将尺度不变泄漏检查、日期单调性检查和缺口审计封装起来，使整个特征矩阵可以通过一次调用完成检查。泄漏阈值使用
# 已声明的 `LEAK_THRESHOLD`；第 4 节的表格说明了为何可将阈值设在该位置：干净特征与泄漏特征之间隔着大部分尺度，
# 因此阈值落在没有测量值的空白区间，而非两个相邻测量值之间。


# %%
class PITValidator:
    """日频价格与特征面板的 point-in-time 验证器。"""

    def __init__(self, df: pl.DataFrame, date_col: str = "timestamp"):
        self.df = df
        self.date_col = date_col
        self.violations: list[dict] = []

    def check_future_leakage(self, feature_col: str, price_col: str = "close") -> dict:
        corr = leakage_corr_scale_invariant(self.df, feature_col, price_col)
        severity = "HIGH" if abs(corr) > LEAK_THRESHOLD else "LOW"
        result = {
            "feature": feature_col,
            "scale_invariant_corr": round(corr, 4),
            "severity": severity,
            "violation": severity == "HIGH",
        }
        if result["violation"]:
            self.violations.append(result)
        return result

    def check_date_gaps(self, max_gap_days: int = MAX_GAP_DAYS) -> dict:
        gaps = (
            self.df.sort(self.date_col)
            .with_columns(pl.col(self.date_col).diff().dt.total_days().alias("gap_days"))
            .filter(pl.col("gap_days") > max_gap_days)
        )
        return {
            "rows": len(self.df),
            "gaps_above_threshold": len(gaps),
            "max_gap_days": int(gaps["gap_days"].max()) if len(gaps) > 0 else 0,
        }

    def check_monotonic_dates(self) -> dict:
        diffs = self.df[self.date_col].diff().drop_nulls().dt.total_days()
        is_sorted = bool((diffs >= 0).all())
        return {"is_monotonic": is_sorted, "violation": not is_sorted}


# %%
spy_features = spy.with_columns(
    pl.col("close").rolling_mean(window_size=MA_WINDOW).alias("ma_short_trailing"),
    pl.col("close").rolling_mean(window_size=MA_WINDOW_LONG).alias("ma_long_trailing"),
    pl.col("close").rolling_mean(window_size=MA_WINDOW, center=True).alias("ma_short_centered"),
    pl.col("close").shift(-1).alias("tomorrow_close"),
).drop_nulls()

validator = PITValidator(spy_features)
validation_table = pl.DataFrame(
    [
        validator.check_future_leakage(f)
        for f in [
            "ma_short_trailing",
            "ma_long_trailing",
            "ma_short_centered",
            "tomorrow_close",
        ]
    ]
)
validation_table

# %%
gap_check = validator.check_date_gaps()
mono_check = validator.check_monotonic_dates()
print(
    f"Date gaps over {MAX_GAP_DAYS} calendar days: "
    f"{gap_check['gaps_above_threshold']} (max {gap_check['max_gap_days']} days); "
    f"monotonic={mono_check['is_monotonic']}"
)
print(f"Features flagged as leaking: {len(validator.violations)} of {validation_table.height}")

# %% [markdown]
# 两个由未来数据构造的特征被标记，而两个后向平均未被标记，符合本节预期的顺序。需要明确这一结果能说明什么、
# 不能说明什么：我们预先知道这些特征的状态，因此这是对验证器的检验，而非对特征的检验。对于尚未审计的特征矩阵，
# 该验证器能够发现表现为与下一期收益相关的泄漏，却无法发现不表现为这种相关性的泄漏；如果某个特征使用了未来的
# 数据，但不是与之评分的价格数据，就会不受影响地通过此检查。

# <a id="8-bitemporal-gdp-via-fred-vintage_date"></a>
#
# ## 8. 使用 FRED `vintage_date` 查询双时态 GDP
#
# 宏观数据会被修订。FRED API 的 `realtime_start` / `realtime_end` 参数会返回某个历史日期**当时已知的**数值。
# `FREDProvider.fetch_ohlcv` 通过 `vintage_date` 参数提供这一功能。
#
# 下方单元需要 `FRED_API_KEY`（可免费申请）；若缺少密钥，数据获取会明确报错，而不会用合成示例替代。

# %%
FRED_API_KEY = os.getenv("FRED_API_KEY")
if not FRED_API_KEY:
    raise RuntimeError(
        "FRED_API_KEY not set. Get a free key at "
        "https://fred.stlouisfed.org/docs/api/api_key.html and export it."
    )

provider = FREDProvider()

gdp_early = provider.fetch_ohlcv(
    "GDP",
    "2023-01-01",
    "2023-09-30",
    frequency="quarterly",
    vintage_date="2023-11-01",
)
gdp_late = provider.fetch_ohlcv(
    "GDP",
    "2023-01-01",
    "2023-09-30",
    frequency="quarterly",
    vintage_date="2024-06-01",
)
provider.close()

revisions = (
    gdp_early.select(["timestamp", pl.col("close").alias("vintage_2023_11_01")])
    .join(
        gdp_late.select(["timestamp", pl.col("close").alias("vintage_2024_06_01")]),
        on="timestamp",
    )
    .with_columns(
        (
            (pl.col("vintage_2024_06_01") - pl.col("vintage_2023_11_01"))
            / pl.col("vintage_2023_11_01")
            * 100
        )
        .round(3)
        .alias("revision_pct")
    )
)
revisions

# %% [markdown]
# 两个 vintage 中较早季度的数值相同，因为到第一个 vintage 日期时它们已经修订至当前数值。最近一个季度则不同：
# 2023 年末查询返回的是 GDP 初值，到 2024 年年中该数值已经发生变化。
#
# 修订幅度按百分比衡量较小，这很常见，也因此容易被忽略。问题不在于某一次修订幅度大小，而在于回测读取当前值时，
# 读到的是决策时点尚不存在的数值；这会影响它涉及的每一条已修订序列。修订方向也不是随机噪声：估计值会向实际
# 发生的情况修订。

# %% [markdown]
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **居中窗口中接近一半的数据来自未来，扩大窗口也不会改善这一点。** 上方对偏移量进行了实测而非假设，因为
#    不同程序库及窗口宽度的奇偶性会改变居中规则。随着窗口变宽，未来数据占比趋近一半，泄漏距离也约按窗口宽度的
#    一半增长。因此，窗口越长，居中平均值会触及更远的未来，而不是减轻违规。图表展示了后果，上方打印的偏移量则
#    对其进行了量化。
#
# 2. **用水平值与收益进行相关性检验无法发现泄漏。** 直接将明日收盘价作为特征时，检验结果接近零，与干净的后向
#    平均值相同。通过该检验的特征矩阵并不能证明自身没有泄漏。
#
# 3. **将相关性两侧都转换到收益空间，同一检验就能发挥作用。** 阈值之所以可设，是因为干净特征与泄漏特征之间
#    隔着大部分数值尺度。若阈值只能放在两个相邻测量值之间，就等于选择阈值来得到一个已知答案。
#
# 4. **交易日时滞必须按行应用，而不是按日期计算。** 根据星期和节假日情况，一个交易日可能对应一至五个自然日，
#    具体数量已在上方打印。按行移动时间戳列，可以直接继承数据所遵循的交易日历。
#
# 5. **宏观面板的时间戳表示统计期，而非发布日期，这一点可以通过测量确认。** 每条低频序列都在每月第一天变化，
#    而发布日历并非如此。面板已经从这些时间戳向前填充，因此看起来完整；再次向前填充不会改变数据，但读取数据列
#    会提前数周获得尚未发布的数值。与加入发布滞后的版本比较，面板自身的数值在四分之三的日期上都不一致，最大
#    失业率差异超过 10 个百分点——2020 年春季，提前知道与尚不知道这项信息，会决定整笔交易。
#
# 6. **宏观数值会修订，因此当前值并非当时可用的数值。** vintage 查询可返回某一日期当时可知的数据。修订会使
#    估计值逐步接近实际结果，而这恰好会美化回测表现。
#
# 7. **检测是兜底措施，不能替代正确构造。** 此处的每项检查都使用了状态预先已知的特征，因此检验的是检查本身。
#    对于未经审计的矩阵，这些检查能发现与目标收益相关的泄漏，却无法发现不相关的泄漏。
#
# **下一步**：`15_survivorship_bias_detection` 会在此处展示的时点正确性基础上，加入资产池成员变化这一维度。
