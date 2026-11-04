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
# <a id="fx-pairs-feature-engineering"></a>
#
# # 外汇货币对：特征工程
#
# 20 个货币对，每天在纽约时间下午 5 点收盘时作出一次决策。下方每一列都回答同一个问题：作出仓位决策时，哪些 bar 已经产生，特征如何利用这些数据？
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 编写特征代码前，明确它回看多远，以及其输入需要多久才会发布。
# - 将日内 bar 按决策日历汇总，使日频特征截至作出决策的下午 5 点收盘，不使用更晚的数据。
# - 验证截去较晚日期后所有数值保持不变，以此区分滚动历史统计量和基于全样本拟合的统计量。
# - 在模型使用特征前，检查特征集的尺度、离散度、冗余性和衰减特征。
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中参考、前置条件和产物
#
# 第 8 章第 8.2–8.4 节，这也是唯一的前置要求：本 notebook 通过 `load_fx_pairs()` 读取 OANDA 四小时即期 bar，并读取 `config/setup.yaml` 中的设置；它不读取其他 notebook 写入的内容。它会生成 `features/financial.parquet`，并在旁边附上 `.digest.json` 文件。[`05_evaluation`](05_evaluation.ipynb) 会读取该 parquet，逐折检验各列是否具有预测能力；[`12_model_analysis`](12_model_analysis.ipynb) 也会回读该文件，以归因已拟合模型使用了哪些特征。六个建模 notebook（从 [`06_linear`](06_linear.ipynb) 到 [`11_causal_dml`](11_causal_dml.ipynb)）会通过共享加载器 `utils.modeling.load_modeling_dataset` 读取它；加载器将其与标签及 [`04_model_based_features`](04_model_based_features.ipynb) 根据相同价格构建的折感知特征连接起来。

# %%
"""外汇货币对：特征工程。"""

from datetime import date

import pandas as pd
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.splitters.calendar import TradingCalendar
from ml4t.engineer.features.momentum import rsi
from ml4t.engineer.features.volatility.garman_klass_volatility import garman_klass_volatility

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.feature_engineering import (
    EPS,
    assert_values_agree,
    assign_families,
    cross_sectional_percentile,
    drawdown_block,
    families_from_config,
    family_coverage,
    momentum_volatility_block,
    plot_coverage_through_time,
    plot_cross_sectional_dispersion,
    plot_feature_distributions,
    plot_persistence,
    plot_redundancy_clusters,
    plot_timing_contract,
    register_frame,
    rolling_zscore,
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_fx_pairs
from utils.artifact_specs import resolve_label_horizon
from utils.paths import display_path, get_case_study_dir

apply_notebook_warning_policy()

CASE_DIR = get_case_study_dir("fx_pairs")
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# 本 notebook 留有一个可选设置供运行者决定。`START_DATE` 为 `None` 时会使用 OANDA 的全部历史数据，与正式运行相同；若要缩短运行范围，可通过 Papermill 覆盖该值，以固定缩减数据集覆盖的时间窗口。货币对数量没有上限，因为分位数列需要足够宽的横截面进行排序，而当前投资范围本身也只有 20 个货币对。

# %% tags=["parameters"]
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 所有窗口、要计算分位数的列、交易周期日历和留出集边界都在 `config/setup.yaml` 中声明，并在此处绑定。流水线其他部分也读取同一文件，因此在 notebook 中重新输入数值，就会为已有定义的问题再创建一份答案。各项设置的用途会在使用处说明；下方打印的四个设置决定后续处理的整体结构。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FAMILIES = families_from_config(setup)
WINDOWS = setup["features"]["windows"]
RANKED = setup["features"]["ranked"]
CARRIER = setup["features"]["null_policy_carrier"]
PERSISTENCE_HORIZON = setup["features"]["persistence_horizon"]
REDUNDANCY_CUT = setup["features"]["redundancy_cut"]
SESSION_CALENDAR = setup["decision"]["session_calendar"]
PERIODS_PER_YEAR = setup["evaluation"]["periods_per_year"]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
CYCLE = int(resolve_label_horizon("fx_pairs", setup["labels"]["primary"], setup).rstrip("Dd"))

print(f"{len(FAMILIES)} feature families are declared, and Section A prints what each one claims")
print(f"The position is re-ranked every {CYCLE} session(s), the gap a feature has to survive")
print(f"Rows begin where {CARRIER} can first hold a value, the longest warmup in the matrix")
print(f"Dates from {HOLDOUT_START} are the holdout; Section D rebuilds the panel without them")

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 假设哪些信息应当具有预测力
#
# 策略在 20 个货币对上按排名进行多空再平衡，因此假设必须是横截面的：相对于自身近期区间显得极端的货币对，会相对其他货币对回归；它能偏离多远，则取决于市场状态。
#
# 这会把特征矩阵分为两类，`role` 列会记录这种划分。**信号**列用于构建排序：包括多预测期收益的滚动 z-score，以及价格在近期交易区间中的位置。效应存在于哪个预测期是一个经验问题，因此每类特征都提供三个预测期的版本，并附带计算标准化值所依据的收益——均值回归和动量是同一测量的相反符号读法。**状态**列描述构建排序时的环境，不参与排序：波动率、价格低于历史窗口峰值的幅度、日内区间宽度，以及整体美元走势。单看数值无法判断列属于哪类，因此在此明确声明角色，而不留待之后推断。
#
# 数值如何表示与数值本身同样重要，因此有 8 个信号和状态列会额外转换为决策日期内的横截面分位数。与原始水平值不同，分位数可跨日期比较。
#
# 特征登记表在 `config/setup.yaml` 中按特征族逐项声明：读取内容、回看长度和延迟。所有滞后均为零——此处没有任何特征等待数据发布——但在这个市场中，这是对交易周期日历的要求，而非对数据供应商的要求；B 节会检验这一点。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "driver hypothesis", "inputs", "lookback (bars)", "lag (bars)", "frame"]
)

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入及其可观测性
#
# 现货外汇从周日晚上到周五晚上持续交易，因此“日”是一个约定而非客观事实；该约定必须与作出决策所依据的日历一致。`config/setup.yaml` 将其固定为纽约时间下午 5 点换日，并指定实现该换日规则的交易场所日历——`02_labels` 也按同一日历汇总数据。
#
# 若日频外汇特征会泄漏信息，问题就出在这一汇总步骤。一个交易周期由其内部产生的 bar 构成，
# 最后一根 bar 作为该周期收盘；再晚一个时隙的 bar 属于下一周期。正是这个边界（而非日历日期）
# 决定下方各特征在其决策时点是否可知，因此必须通过断言检查，而不能只作描述。周期收盘
# 取快照前最后一笔成交价，而非恰好标记在快照时点的价格：美国市场假日时，
# 报价数据可能提前数小时变少，收盘价就是最后一笔成交价，也就是决策在快照时点
# 实际能够看到的价格。bar 时间戳会保留在 `bar_ts` 列中，开盘价和收盘价
# 都按该列排序后选取，因为 group-by 不保证保留行顺序。

# %%
bars = load_fx_pairs(frequency="4h", start_date=START_DATE).select(
    ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
)
sessions = TradingCalendar(SESSION_CALENDAR).get_sessions(
    pd.DatetimeIndex(bars["timestamp"].to_pandas())
)
bars = (
    bars.rename({"timestamp": "bar_ts"})
    .with_columns(pl.Series("timestamp", sessions.values).cast(pl.Date))
    .drop_nulls("timestamp")
)
prices = (
    bars.group_by(["symbol", "timestamp"])
    .agg(
        pl.col("open").sort_by("bar_ts").first().alias("open"),
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").sort_by("bar_ts").last().alias("close"),
        pl.col("volume").sum().alias("volume"),
        pl.col("bar_ts").max().alias("_last"),
    )
    .sort(["symbol", "timestamp"])
)
assert prices.filter(pl.col("_last").dt.date() > pl.col("timestamp")).height == 0, (
    "a session absorbed a bar dated after its own decision date"
)
# Garman-Klass 方差代理值只有在 bar 的最高价不低于开盘价和收盘价、最低价不高于二者时才非负。若 bar 格式错误，窗口均值可能为负数，开平方后会静默变成空值；因此在此检查输入，而不是等到下游再保护输出。
assert prices.select(
    (
        (pl.col("high") >= pl.max_horizontal("open", "close"))
        & (pl.col("low") <= pl.min_horizontal("open", "close"))
    ).all()
).item(), "an OHLC bar does not bracket its own open and close"
prices = prices.drop("_last")
print(f"{len(prices):,} sessions over {prices['symbol'].n_unique()} pairs")
print(f"{prices['timestamp'].min()} to {prices['timestamp'].max()}")

# %% [markdown]
# 20 个货币对并非 20 个相互独立的市场；市场的分组方式会影响下方特征的表现。其中 7 个货币对的一侧是美元，因此会共享美元走势，这就是 C.5 节要测量的共同成分。美元位于货币对的哪一侧也很重要，而且这 7 个货币对并不相同：在 `EUR_USD` 中美元是报价货币，在 `USD_JPY` 中则是基准货币，因此同一美元变动会让两个报价朝相反方向变化；C.5 计算平均值前必须先为每个货币对确定符号。其余货币对中有 6 个日元交叉盘，它们会随本国利率周期共同变动，而且在三类货币对中日波动区间最大；最后 7 个是欧洲货币和澳大拉西亚货币之间的交叉盘。所有货币对的交易周期数相同，因此面板平衡，下方特征无需处理样本中途新增或退出的货币对。
#
# 区间列以基点（1 个基点为 0.01%）表示，这已经是对价格水平进行过缩放；正因如此，下方每个特征都是收益或比率，而非价格。不同货币对的报价尺度相差多个数量级，因此同样一个单位的变动在不同货币对中含义不同；下表还显示，即使经过缩放，各货币对每个交易周期的变动幅度仍不相同。

# %%
_base, _quote = pl.col("symbol").str.head(3), pl.col("symbol").str.tail(3)
universe = (
    prices.with_columns(
        pl.when((_base == "USD") | (_quote == "USD"))
        .then(pl.lit("dollar pair"))
        .when((_base == "JPY") | (_quote == "JPY"))
        .then(pl.lit("yen cross"))
        .otherwise(pl.lit("other cross"))
        .alias("block"),
        (1e4 * (pl.col("high") - pl.col("low")) / pl.col("close")).alias("_range_bp"),
    )
    .group_by(["symbol", "block"])
    .agg(
        pl.len().alias("sessions"),
        pl.col("_range_bp").median().round(0).alias("median daily range (bp)"),
    )
    .sort("symbol")
)
with pl.Config(tbl_rows=universe.height):
    display(universe)

# %% [markdown]
# <a id="c-feature-construction-one-subsection-per-family"></a>
#
# ## C. 特征构建：每个特征族一个小节
#
# <a id="c1-momentum-volatility-and-their-differences"></a>
#
# ### C.1 动量、波动率及其差值
#
# 同一个历史回看窗口可计算三个量，并由共享辅助函数一次完成：窗口收益、其中日对数收益的年化标准差，以及二者之比（历史窗口 Sharpe 比率）。从三个角度读取同一窗口，可以区分平稳变动与单次跳跃。
#
# 另外几项是本投资范围特有的。`mom_skip_recent` 表示截至决策前一个月停止的年度收益，因为外汇走势最近一个月最可能反转；舍弃这一段可以检验较慢的趋势是否仍然存在。`accel_21_63` 和 `accel_63_126` 是不同预测期之间的差值，用于判断趋势是在加速还是减弱。

# %%
def momentum_features(df: pl.DataFrame) -> pl.DataFrame:
    """返回共享的滚动特征块，以及本案例研究据此构建的差值特征。"""
    df = momentum_volatility_block(
        df,
        entity="symbol",
        return_windows=WINDOWS["momentum"],
        volatility_windows=WINDOWS["close_to_close_volatility"],
        periods_per_year=PERIODS_PER_YEAR,
    ).rename({f"vol_{w}d": f"vol_cc_{w}d" for w in WINDOWS["close_to_close_volatility"]})
    held = pl.col("close").shift(WINDOWS["skip_recent"]).over("symbol")
    start = pl.col("close").shift(WINDOWS["momentum"][-1]).over("symbol")
    return df.with_columns(
        (held / start.clip(lower_bound=EPS) - 1).alias("mom_skip_recent"),
        (pl.col("ret_21d") - pl.col("ret_63d")).alias("accel_21_63"),
        (pl.col("ret_63d") - pl.col("ret_126d")).alias("accel_63_126"),
    )


# %% [markdown]
# <a id="c2-garman-klass-volatility"></a>
#
# ### C.2 Garman-Klass 波动率
#
# 收盘到收盘标准差只使用相隔一个交易周期的两个价格，忽略期间发生的一切，因此某个周期内价格大幅变动后又回到原位时，会被看作平静。Garman-Klass 估计量使用 bar 中的全部四个价格，将最高价至最低价区间与开盘至收盘变动结合起来：
#
# $$\sigma^2_{GK} = \tfrac{1}{2}\left(\ln\tfrac{H}{L}\right)^2 - (2\ln 2 - 1)\left(\ln\tfrac{C}{O}\right)^2$$
#
# 对真实波动率相同的交易周期而言，该估计量的噪声比收盘到收盘估计低数倍，因此第 8 章在此采用它：外汇交易周期的大部分离散信息体现在价格区间中。各列采用窗口方差均值的平方根并进行年化，因此与旁边的收盘到收盘标准差处于同一尺度。两个比率反映市场状态而非绝对水平：用短窗口对照长窗口，可以判断离散度正在上升还是下降，这是单个窗口无法回答的。


# %%
def volatility_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算四个窗口下的 Garman-Klass 标准差，以及它们之间的两个比率。"""
    short, mid, long = (WINDOWS["garman_klass"][i] for i in (0, 1, -1))
    return df.with_columns(
        garman_klass_volatility(
            "open", "high", "low", "close", period=w, trading_periods=PERIODS_PER_YEAR
        )
        .over("symbol")
        .alias(f"vol_gk_{w}d")
        for w in WINDOWS["garman_klass"]
    ).with_columns(
        (pl.col(f"vol_gk_{short}d") / pl.col(f"vol_gk_{mid}d").clip(lower_bound=EPS)).alias(
            f"vol_ratio_{short}_{mid}"
        ),
        (pl.col(f"vol_gk_{mid}d") / pl.col(f"vol_gk_{long}d").clip(lower_bound=EPS)).alias(
            f"vol_ratio_{mid}_{long}"
        ),
    )


# %% [markdown]
# <a id="c3-mean-reversion-z-scores-channel-position-and-bollinger-b"></a>
#
# ### C.3 均值回归：z-score、通道位置和布林带 %B
#
# 这些是构建排序所用的列。每种多周期收益都根据其自身过去一年的历史数据标准化，因此 z-score 表示该变动对于该货币对有多异常，而非价格绝对变化有多大。上方投资范围表正说明了这样做的原因：同样的价格变动，对日内区间最大的货币对而言并不突出，对区间最窄的货币对而言却很大；只有将每个货币对都相对于自身历史标准化，才能在排序日进行比较。
#
# 通道位置和布林带 %B 衡量的是价格水平而非变动：价格处于近期交易区间的什么位置？通道位置依据窗口内收盘价的最高值和最低值测量，因此区间底部为 0，顶部为 1。布林带则用收盘价移动平均线及其上下两个标准差取代高低区间，所以货币对波动变大时，带宽会随之扩大，而不再被窗口内某个较早的极值固定住。%B 表示收盘价位于两条布林带之间的哪个位置，取值同样介于 0 和 1：
#
# $$\%B = \frac{C - (\mu - 2\sigma)}{4\sigma}$$
#
# 价格偏离均值超过两个标准差时，%B 会超出该区间，因此这一列可能略低于 0 或高于 1，而非在端点处截断。三个特征都是针对单个货币对计算的滚动历史统计量，不会跨货币对或跨整个样本估计。

# %%
def mean_reversion_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算多预测期收益的滚动 z-score，以及两个区间位置特征。"""
    bb, close = WINDOWS["bollinger"], pl.col("close")
    hi = {w: close.rolling_max(w).over("symbol") for w in WINDOWS["channel"]}
    lo = {w: close.rolling_min(w).over("symbol") for w in WINDOWS["channel"]}
    mid = close.rolling_mean(bb).over("symbol")
    sd = close.rolling_std(bb).over("symbol")
    return df.with_columns(
        *[
            rolling_zscore(f"ret_{h}d", WINDOWS["zscore"], "symbol").alias(f"zscore_{h}d")
            for h in WINDOWS["zscore_horizons"]
        ],
        *[
            ((close - lo[w]) / (hi[w] - lo[w]).clip(lower_bound=EPS)).alias(f"channel_pos_{w}d")
            for w in WINDOWS["channel"]
        ],
        pl.when(sd > 0).then((close - (mid - 2 * sd)) / (4 * sd)).alias(f"bollinger_pctb_{bb}d"),
    )


# %% [markdown]
# <a id="c4-drawdown-range-and-oscillators"></a>
#
# ### C.4 回撤、区间和振荡指标
#
# `max_dd_63d` 表示价格低于过去一个季度最高收盘价的比例，因此创新高时为零，否则为负值。这是*当前*回撤，而非窗口内任意时点的最大峰谷跌幅：二者是不同统计量。若某货币对在季度初下跌、之后完全收复失地，则当前回撤为零，而最大回撤仍会记录完整跌幅。
#
# 相对强弱指数 RSI 会比较历史回看窗口内收涨周期的价格涨幅与收跌周期的价格跌幅，再将比较结果映射到 0–100 范围；涨跌幅相等时为 50。它采用 Wilder 递归平均，每个新周期按权重 `1/period` 并入当前平均值，而非对最近 `period` 个周期直接取均值。二者在相同数据上会得到不同结果，库实现的是 Wilder 约定。
#
# 最后两个特征族更直观。`avg_range_*` 是最高价与最低价之差占收盘价的比例，并在窗口内取平均，反映货币对每个周期的典型波动幅度。`price_to_ma_*` 表示价格高于或低于自身移动平均线的幅度。

# %%
def drawdown_range_and_oscillators(df: pl.DataFrame) -> pl.DataFrame:
    """计算低于历史窗口峰值的幅度、归一化区间、RSI 和趋势比率。"""
    close = pl.col("close")
    rng = (pl.col("high") - pl.col("low")) / close.clip(lower_bound=EPS)
    return drawdown_block(df, entity="symbol", windows=WINDOWS["drawdown"]).with_columns(
        *[rng.rolling_mean(w).over("symbol").alias(f"avg_range_{w}d") for w in WINDOWS["range"]],
        *[rsi("close", period=p).over("symbol").alias(f"rsi_{p}d") for p in WINDOWS["rsi"]],
        *[
            (close / close.rolling_mean(w).over("symbol").clip(lower_bound=EPS) - 1).alias(
                f"price_to_ma_{w}d"
            )
            for w in WINDOWS["moving_average"]
        ],
    )


# %% [markdown]
# <a id="c5-the-dollar-factor"></a>
#
# ### C.5 美元因子
#
# 20 个货币对中有 7 个包含美元这一侧，因此共享一个不属于特定货币对的共同成分。代理变量是这 7 个货币对收益的带符号平均值，方向正是 B 节提示的内容：`EUR_USD` 上涨意味着美元走弱，而 `USD_JPY` 上涨意味着美元走强，因此美元作为报价货币的货币对要以收益取反后计入平均。符合条件的 7 个货币对直接根据 symbol 识别，而非在此手动列出，因此代理变量会随投资范围变化。
#
# 这是一个透明的平均值，而非估计得到的因子：不拟合载荷，也不做回归。平均值基于对数收益，因此按预测期累积时可以直接求和；聚合值就是该代理变量自身的累计变动，而非其近似值。
#
# 随后使用过去一年的滚动相关性，测量每个货币对与代理变量的联动程度；两条序列都截至决策时点。该指标是相关系数而非回归斜率，因此列名使用 `usd_corr_63d`：取值范围为 -1 到 1，反映该货币对跟随美元走势的*可靠程度*；Beta 衡量的则是变动幅度，并会随货币对自身波动率变化，即使两者关系没有改变也可能变化。连接后会重新排序数据框：滚动窗口按行顺序读取，而非根据时间戳列读取，并且 join 不保证顺序。

# %%
def dollar_factor(df: pl.DataFrame) -> pl.DataFrame:
    """计算三个预测期的带符号美元代理变量，以及各货币对与该代理变量的相关性。"""
    base, quote = pl.col("symbol").str.head(3), pl.col("symbol").str.tail(3)
    signed = (
        df.filter((base == "USD") | (quote == "USD"))
        .with_columns(
            pl.when(base == "USD")
            .then(pl.col("log_return"))
            .otherwise(-pl.col("log_return"))
            .alias("_usd")
        )
        .group_by("timestamp")
        .agg(pl.col("_usd").mean().alias("usd_factor_1d"))
        .sort("timestamp")
    )
    signed = signed.with_columns(
        pl.col("usd_factor_1d").rolling_sum(h).alias(f"usd_factor_{h}d") for h in WINDOWS["dollar"]
    )
    return (
        df.join(signed, on="timestamp", how="left")
        .sort(["symbol", "timestamp"])
        .with_columns(
            pl.rolling_corr(
                pl.col(f"ret_{h}d"),
                pl.col(f"usd_factor_{h}d"),
                window_size=WINDOWS["dollar_exposure"],
            )
            .over("symbol")
            .alias(f"usd_corr_{h}d")
            for h in WINDOWS["dollar"]
        )
    )


# %% [markdown]
# <a id="c6-cross-sectional-position-and-the-whole-construction"></a>
#
# ### C.6 横截面位置及完整特征构建
#
# 被排序的列会在各自决策日期内转换为横截面分位数。策略根据排序进行多空交易，因此它能利用的是相对位置；与原始水平值不同，分位数可以跨日期比较。分组只依据决策时间戳，因此统计量只读取该时点的 20 行，不读取其他日期。


# %%
def build_features(df: pl.DataFrame) -> pl.DataFrame:
    """将全部特征构建步骤合为一个函数，便于 D 节在较短面板上重新运行。

    最后一步会将 NaN 转换为 null。部分库函数用 NaN 填充预热期，另一些则填充 null；NaN 是伪装成数值的缺失值：`is_not_null` 会将其判为非空，导致预热审核和覆盖率图把空白区间误判为已覆盖。
    """
    df = (
        df.pipe(momentum_features)
        .pipe(volatility_features)
        .pipe(mean_reversion_features)
        .pipe(drawdown_range_and_oscillators)
        .pipe(dollar_factor)
        .with_columns(
            cross_sectional_percentile(col, "timestamp").alias(f"rank_{col}") for col in RANKED
        )
    )
    return df.with_columns(pl.col(pl.Float32, pl.Float64).fill_nan(None))


EXCLUDED = {"symbol", "timestamp", "open", "high", "low", "close", "volume", "log_return"}
built = build_features(prices)
feature_cols = [c for c in built.columns if c not in EXCLUDED]
print(f"{len(built):,} sessions carrying {len(feature_cols)} features")

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时序约定
#
# 每个特征都对时序作出两项承诺：向前读取多少根 bar，以及它所描述期间的数据要过多久才能获得。两者共同决定该特征最早可用于哪个决策时点，也就是 A 节登记表声明的内容。本节会逐项核查：构建过程实际读取的窗口是否正确、列是否会在窗口填满前就出现数值，以及数值是否依赖未来日期。
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 各项构建读取了什么
#
# 上述构建过程包含三类操作。**滚动窗口**以当前行为终点，在单个货币对内部固定向前读取若干根 bar。**横截面统计量**——分位数和美元代理变量——按决策时间戳计算，因此会读取该日期的所有货币对，不读取其他日期。**连接**会将代理变量广播回面板，之后再显式排序，这样读取该数据的滚动相关性就能获得预期顺序。
#
# 下图展示登记表中的回看窗口：每根 bar 从决策时点向左延伸，其长度对应该特征族读取的交易周期数，并在最早输入处结束。应重点查看右边界。若某个特征的输入有发布延迟——例如调查数据、修订后的基本面数据，或次日早晨才到达的交易所文件——其 bar 就会比决策线短一截，二者之间的数据都是决策时点无法获得的信息。此处所有输入都是纽约时间下午 5 点收盘时已经产生的即期 bar，因此每根 bar 都延伸到决策线。

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="trading sessions",
    title="Nothing waits to publish: every family reads up to the decision",
    subtitle="Register lookback per family; a gap at the right edge would be an information lag",
    alt=(
        "Horizontal bars, one per family, each extending leftward from the decision line by that "
        "family's declared lookback - shortest for range and drawdown, longest for the dollar "
        "factor and mean reversion. Every bar reaches the line, so no family shows a lag gap."
    ),
)

# %% [markdown]
# <a id="d2-warmup"></a>
#
# ### D.2 预热期
#
# 历史回看窗口必须有足够的 bar 才能生成数值。此处通过审核实际检查所需长度，而非只作描述：若某列在窗口尚未填满时就已有数值，就说明它读取了不存在的 bar，审核会对此报错。最长的两个预热期由多个窗口串接而成，而非单一窗口：`zscore_126d` 需要先计算 126 个交易周期的收益，再用此前一年的这些收益进行标准化；`usd_corr_63d` 则要在一年交易周期上计算预测期收益的相关性。审核结果逐列显示声明的预热期，以及首次实际得到数值的 bar。若某货币对自身历史较短，特征可能比声明窗口更晚填满，但绝不会更早。

# %%
warmup_audit(
    built,
    {
        "zscore_126d": WINDOWS["zscore"] + WINDOWS["zscore_horizons"][-1],
        "usd_corr_63d": WINDOWS["dollar_exposure"] + WINDOWS["dollar"][-1],
        "ret_252d": WINDOWS["momentum"][-1],
        "sharpe_252d": WINDOWS["momentum"][-1],
        "vol_gk_252d": WINDOWS["garman_klass"][-1],
        "price_to_ma_252d": WINDOWS["moving_average"][-1],
        "channel_pos_126d": WINDOWS["channel"][-1],
        "max_dd_63d": WINDOWS["drawdown"][0],
        "rsi_14d": WINDOWS["rsi"][0],
    },
    entity="symbol",
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 截去留出集后，历史特征不变
#
# 滚动历史统计量和日期内横截面统计量有一项值得直接核验的共同性质：若将面板截断在留出集之前重新计算，共同日期上的数值应完全相同。对整列数据拟合的参数——例如缩尾边界、缩放器或编码器——则不具备这一性质，因为截短数据列会改变拟合参数，并影响其应用到的每一行。分别构建完整面板和截短面板并逐项比较，就能一次性检查全部特征列，而非抽样检查；也无需事先标出哪些变换会拟合参数。一侧是数值而另一侧为空值也会计为差异，避免空值跳过式比较掩盖这类问题。
#
# 若任一列发生变化，比较就会抛出异常，因此能够执行到下一个单元格本身就是结果。下方展示其中三行：一个滚动历史统计量、一个日期内分位数和一个滚动相关性；每行都报告比较的行数，以及两个构建结果之间的最大差异。

# %%
seal = assert_values_agree(
    built.filter(pl.col("timestamp") < HOLDOUT_START),
    build_features(prices.filter(pl.col("timestamp") < HOLDOUT_START)),
    columns=feature_cols,
    keys=["timestamp", "symbol"],
)
seal.filter(pl.col("column").is_in(["zscore_126d", "rank_ret_126d", "usd_corr_63d"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 矩阵组装与覆盖率
#
# 面板键由 `symbol` 和 `timestamp` 组成。原始 OHLC、成交量和中间对数收益都不纳入矩阵：它们是特征的输入；时间戳为 `t` 的对数收益，对应的是前一个交易周期的主要标签。若将它与该标签并列交给模型，模型就会提前一行读取答案。矩阵中最短的历史收益窗口覆盖一个交易周。
#
# 只应用一次空值策略，并且采用裁剪而非填补：不作插补、不向前填充，也不填零，因为填补出的预热期数值并非窗口实际计算所得。每个货币对的行从其最长的历史窗口计算链首次可以产生数值的时点开始——基于 126 个交易周期收益计算的 z-score 还需额外回看一年的历史数据进行标准化；到此时，所有较短窗口也都已填满。下方断言将此要求落实为可验证条件，而非停留在意图层面。

# %%
features = (
    built.select(["timestamp", "symbol", *feature_cols])
    .drop_nulls(subset=[CARRIER])
    .sort(["timestamp", "symbol"])
)
assert features.select(["timestamp", "symbol"]).is_duplicated().sum() == 0, "duplicate panel key"
assert features.null_count().sum_horizontal().item() == 0, "the null policy left a gap behind"
assignment = assign_families(feature_cols, FAMILIES)
print(
    f"{len(feature_cols)} features, {len(features):,} rows, {features['symbol'].n_unique()} pairs"
)
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}")
print(f"null policy dropped {len(built) - len(features):,} warmup rows")
register_frame(FAMILIES, feature_cols).select(["family", "columns", "role", "representation"])

# %% [markdown] tags=["results"]
# 矩阵包含 **53 个特征**，覆盖 **20 个货币对**的 **69,940 行**，时间范围为 **2012-06-19** 至
# **2025-12-31**。空值策略剔除了 **7,540 行**，全部位于每个货币对历史开头的预热区间。

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 随时间变化的覆盖率
#
# 图绘制在应用空值策略*之前*的面板上，因此可以看出该策略的用途。随着每个特征族的最长窗口逐渐填满，其覆盖率上升至完整覆盖；虚线边界标记输出矩阵保留的第一个交易周期。应分别看边界两侧：左侧上升段是策略剔除的区间；右侧始终为 1 的平坦部分，是上方单元格中断言的内容，按月绘出。

# %%
plot_coverage_through_time(
    family_coverage(built.select(["timestamp", *feature_cols]), assignment, every="1mo"),
    warmup_boundary=features["timestamp"].min(),
    title="Each family fills as its longest window does, and never thins again",
    subtitle="Monthly non-null share per family before the policy, with the boundary drawn",
    alt=(
        "Non-null share by feature family, on an axis from zero to one. Every family starts at "
        "zero and climbs to one during the first eighteen months as its longest window fills, "
        "the short-window families first and mean reversion last. A dashed line in mid-2012 marks "
        "where the null policy starts, and every line is flat at one from there to the end."
    ),
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征概貌
#
# 四项属性决定这个矩阵是否可用：每个特征的数值尺度、横截面是否有足够分歧可供排序、多列中有多少是以不同名称表示的同一排序，以及特征值能持续多久。`05_evaluation` 会在每个折上检验其中是否有特征具备预测能力。
#
# <a id="f2-feature-distributions"></a>
#
# ### F2. 特征分布

# %%
plot_feature_distributions(
    features,
    ["zscore_21d", "zscore_63d", "zscore_126d"] + [f"channel_pos_{w}d" for w in WINDOWS["channel"]],
    title="Z-scores stay centred; channel position banks against its edges",
    subtitle="The mean-reversion family the ranking is formed on, display tails clipped",
    alt=(
        "Six histograms in two rows. The top row holds the trailing z-scores of the three "
        "horizon returns, each a broad single-peaked body roughly centred on zero. The bottom row "
        "holds channel position at the same windows, bounded by zero and one with mass banked "
        "against both ends."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 横截面离散度随时间的变化
#
# 横截面策略要求不同货币对之间存在差异。若某个日期的范围收缩为零，无论特征平均水平如何，都没有可排序的内容。本案例中这种情况从未发生；这只是必要条件，而非有效预测的证据：范围有宽度表示可以形成排序，不代表排序具有预测能力。

# %%
plot_cross_sectional_dispersion(
    features,
    "zscore_63d",
    every="1mo",
    title="The band never narrows: there is always a ranking to form",
    subtitle="Tenth to ninetieth percentile of the three-month return z-score across the pairs",
    alt=(
        "Shaded band of the tenth to ninetieth percentile of the three-month return z-score by "
        "month, with the median drawn through it. The band is between two and three units wide in "
        "every year of the sample and never approaches zero width. The median wanders between "
        "roughly minus one and plus one and a half, and shows no trend."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 冗余结构
#
# 两列若给出相同排序，就属于冗余，无论它们的公式看起来多么不同。因此聚类距离使用 $1 - |\rho_s|$：$\rho_s$ 是两列间的秩相关，取绝对值就会将一个特征与其相反数视为同一事物。树会在配置声明的秩相关阈值处截断，图中以虚线绘出，副标题中也会注明。聚类采用平均链接，因此簇内成员*平均而言*彼此足够接近，而非每一对成员都必须达到该阈值。应将结果仅作为冗余筛查：这些列大体同意哪些货币对偏高、哪些偏低，说明它们可能只是同一测量的多个名称。
#
# 树主要按预测期而非特征族聚类。最大的三个簇分别对应短、中、长窗口，且每个簇都会混合不同特征族：短窗口簇中包括收益、风险调整收益、z-score、通道位置、布林带 %B、振荡指标、趋势比率和两个分位数列，预测期都约为一个月。有两列跨预测期聚类——季度回撤进入中窗口簇，较长周期的振荡指标进入长窗口簇——这表示它们与其他窗口的特征给出相同排序，而非与自身特征族聚在一起。
#
# 波动率列是例外：它们跨越所有窗口彼此聚类，而非与旁边的信号列聚在一起。未能归入任何簇的列与聚在一起的列同样值得关注：三个美元因子汇总值、两个波动率比率、两个加速度列和最长周期 z-score 都在截断线以上单独成列，因此它们是矩阵中唯一未被其他列重复排序信息的特征。树无法决定一个簇中应保留哪个成员，因为这需要样本外的评判标准；`05_evaluation` 会逐折进行测量。

# %%
clusters = plot_redundancy_clusters(
    features,
    feature_cols,
    cut=REDUNDANCY_CUT,
    title="Horizon groups the signal families; volatility groups on its own",
    subtitle=(
        r"Average linkage on $1 - |\rho_s|$, cut at a rank correlation of "
        f"{REDUNDANCY_CUT}"
    ),
    alt=(
        "Dendrogram of every feature in the matrix. Three large clusters each hold one horizon "
        "and mix every signal family in it: the short-window return, risk-adjusted return, "
        "z-score, channel position, Bollinger %B, oscillator, trend ratio and percentile columns "
        "join together, and the medium and long windows do the same. A fourth cluster holds the "
        "volatility levels and the average range from every window. Eight columns sit alone above "
        "the cut - the three dollar-factor aggregates, the two volatility ratios, the two "
        "acceleration columns and the 126-session z-score."
    ),
)
print(f"{len(set(clusters.values()))} redundancy clusters at the drawn cut")

# %% [markdown] tags=["results"]
# 将冗余树截断后，**53 个特征**形成 **16 个簇**，因此矩阵中的大多数特征都重复了其他列已有的排序信息。

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排序稳定性
#
# 再平衡频率为日频，因此右图比较策略实际再平衡的连续交易周期之间的排序。在这一频率下，横截面排序没有区分度——一个交易周期太短，所有特征都保持原有排序——真正携带信息的是左图中延伸至一个季度的特征自相关。该值按每个货币对计算，使用相隔恰好一个滞后期的观测，再对货币对取中位数，并通过货币对重采样得到自助法区间。若将所有“货币对-日期”观测合并计算相关性，只要不同货币对的水平值各异，结果就会偏高，无论各自是否真的具有持续性。这样解读时，该图可以区分哪些列是状态、哪些是信号；同时，短期 z-score 在滞后期达到自身窗口长度时降至零，表示该时点的值已无法提供前一个窗口的额外信息。

# %%
plot_persistence(
    features,
    ["zscore_21d", "zscore_126d", "channel_pos_63d", "vol_gk_63d", "rsi_14d"],
    entity="symbol",
    max_lag=PERSISTENCE_HORIZON,
    decision_dates=features["timestamp"].unique().sort().to_list(),
    title="Every feature survives a session; only the long windows survive a quarter",
    subtitle=f"Median over pairs; rank correlation across consecutive {CYCLE}-session rebalances",
    alt=(
        "Two panels. On the left, autocorrelation against lag out to a quarter. Three-month "
        "Garman-Klass volatility decays slowest and is still near a half at the right edge, the "
        "126-session z-score is around a third, and the 63-session channel position, the "
        "21-session z-score and the 14-day oscillator have all reached zero by then - the short "
        "z-score crossing zero at a lag equal to its own window and staying slightly negative. "
        "The bootstrap ribbons are narrow throughout. On the right, the cross-sectional rank "
        "correlation between consecutive sessions is close to one for all five features, with "
        "volatility highest and the oscillator lowest."
    ),
)

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 写出产物
#
# parquet 文件旁会写入一个小型 JSON sidecar。sidecar 记录表内容哈希、行数、键列，以及生成该表所用价格面板的同类哈希。哈希基于数据值而非文件字节计算，因此重新写入 parquet、调整行顺序或改变压缩方式都不会改变哈希；而任一特征值发生变化都会使其改变。这样，任何人只需读取这两个文件，就能确认“磁盘上的产物是否由当前代码生成”，而无需重新推导整张表并逐列比较。

# %%
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=["symbol", "timestamp"],
    written_by="case_studies/fx_pairs/03_financial_features.py",
    inputs={"load_fx_pairs:4h": value_digest(prices)},
)
print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')} under digest {record['digest']}")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵包含什么，以及它应当提供什么
#
# 对本阶段刚写出的文件有两个问题。第一个是各列包含什么：有多少空值、恰好为零的值有多少、极端值离分布主体有多远、是否存在常量列。若某项指标越过阈值，需要给出解释，但仅凭这一点无法得出结论。
#
# 第二个问题无法通过空值计数回答。**覆盖率应以标签声明的键集合为参照，而非以此矩阵碰巧包含的行作为参照**。若标签应有一百万行，矩阵却只输出一千行，那么即使矩阵没有任何空值，它仍然是错误的；由于缺失行根本不存在，矩阵内部也无法指出这一点。带有标签却没有特征行的 `(symbol, timestamp)` 无法用于模型评分，因此在任何模型拟合之前就会同时从所有特征族中丢失。
#
# 相对于该参照值出现缺口，并不一定就是缺陷，因此矩阵会先声明哪些位置允许缺失。只应用一套空值策略，并指定每行都必须有值的唯一特征；该特征的预热成本来自两个窗口相加，而非单个窗口：`zscore_126d` 对一个 126 交易周期收益再用 252 个交易周期的历史回看窗口进行标准化。因此，某个货币对必须至少有 377 个历史周期才能产生数值，而非仅 252 个 z-score 窗口所暗示的数量。若只声明外层窗口，就会把所有货币对内层窗口造成的缺失都错误地报告为缺陷。下方预算根据特征名称和配置窗口自动计算，而非手动填写，并且按货币对计数。最终核验要回答的是剩余缺口：即某个货币对自身历史区间内、无法由任何窗口解释的缺失键。

# %%
CARRIER_HORIZON = int(CARRIER.split("_")[1].rstrip("d"))
LEADING_BUDGET = WINDOWS["zscore"] + CARRIER_HORIZON - 1
print(
    f"leading budget {LEADING_BUDGET} sessions = {CARRIER_HORIZON} of return behind {CARRIER} "
    f"plus {WINDOWS['zscore']} standardizing it, less the row they share"
)

report = quality_report(
    features,
    name="financial features",
    key_columns=["symbol", "timestamp"],
    expected=label_universe(CASE_DIR, keys=["symbol", "timestamp"]),
    keys=["symbol", "timestamp"],
    entity="symbol",
    session="timestamp",
    expected_missing={
        "leading": (
            LEADING_BUDGET,
            f"the return horizon and standardizing window behind {CARRIER}",
        )
    },
)
render_quality_report(report)

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 最终核验
#
# **标签声明的键覆盖率为 90.27%，且缺失的 7,540 个键全部来自该特征的预热期。**20 个货币对都恰好缺少 377 个周期，没有一个缺少 378 个：中位数和最大值相同，因此没有需要解释的分布差异。这正是 `zscore_126d` 需要 126 个周期的收益再用额外 252 个周期进行标准化所造成的全部缺口**。剩余缺失为零。**
#
# 缺失数量一致，才让这一结果清晰可读。面板中每个货币对在每个交易周期都有报价，因此正确的预热期应当对所有货币对相同；若某个货币对缺失数量不同，就说明其价格历史开始较晚或存在缺口，但这里并未发现此类情况。**另有 20 个键有特征行却没有标签**——每个货币对对应其最后一个交易周期，因为一周期前向收益没有下一期价格。
#
# 值得明确说明 90.27% 所代表的含义，而不只是列出一个百分比：在 3,874 个交易周期的面板中，377 个周期的预热期占去约十分之一的样本，换来的是模型阶段可用于排序的标准化多预测期收益。这是本 notebook 作出的设计选择，读者现在可以看到它的代价。
#
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **编写特征前声明每项特征回看多远**。配置中为每个特征族声明一个回看窗口和一个滞后期；预热断言、时序图和特征登记表都会读取这些声明值，而非从代码重新推导。因此，若实际窗口与声明不符，就会抛出异常，而不会悄悄通过。
# - **在永不收市的市场中，正确汇总才能让特征变得可知**。日频外汇特征只有在交易周期边界与实际决策所用换日时点一致时，才能在决策时获得；因此 B 节会断言并核对该边界，而非只作说明。
# - **通过重新构建而非阅读代码来检查是否存在拟合变换**。截去较晚日期后重建整个面板并逐值比较，能发现任何基于全样本估计的内容，包括此前没人意识到会拟合参数的变换。
# - **建模前先查看特征矩阵**。分布、离散度、冗余性和衰减情况分别决定特征是否可用：没有横截面差异的特征无法排序；若特征的排序在再平衡周期内就已衰减，也无法按该频率交易。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 此处没有套息特征，而套息是该资产类别中研究记录最充分的效应。构建套息特征需要货币对两侧的利率差，而 OANDA 即期数据流不含该信息，因此矩阵无法说明持仓所赚取的收益。下游所有结论都只涉及即期价格动态。
# - 美元代理变量是 7 个货币对收益的带符号等权平均，并非估计得到的因子。它无法描述欧元或日元板块，而此处的交叉盘也会大量暴露于这些板块。
# - 即期数据中的成交量是单一交易场所的 tick 数，而非成交名义金额，因此这里只通过日内区间间接使用成交量，不将其作为参与度特征。
# - 此处所有特征都是预先设定的规则。`04_model_based_features` 会增加模型自身输出的特征，其规则将从数据中估计。
