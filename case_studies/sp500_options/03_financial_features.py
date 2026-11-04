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
# <a id="sp-500-options-feature-engineering"></a>
#
# # 标普 500 期权：特征工程
#
# 本案例研究的论点是：期权隐含方差的定价高于随后实际实现的方差，而且不同标普 500 成分股之间的差距大小不同。此处构建的矩阵包含这一差距、其报价所依据的波动率曲面、用于对照的已实现波动率，以及为收取该溢价而必须卖出的跨式组合成本。
#
# 数据的一项属性决定了下文所有窗口的计数方式：30 日平值跨式组合**并非每只股票、每个交易时段都有挂牌报价**，B.1 节会测量相邻两次报价相隔超过一个交易时段的频率。因此，按跨式组合行数计出的窗口并不等于按交易时段计出的窗口；本 notebook 按交易时段计数。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 对每组特征明确记录向前回看多少个交易时段、最新输入有多旧，并在编写代码前把这两个数写入配置
# - 在标的的交易时段网格上计数每个滚动窗口，而不是按某个间歇性报价的合约所占据的行计数
# - 区分实际交易对象——跨式组合及其价格对标的价格、时间和波动率的敏感性——与预测对象，即期权报价所隐含的波动率；并在同一交易日有报价的股票之间比较后者
# - 证明留出期被暂时剔除时，每个特征值都保持不变
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中参考、前置条件与制品
#
# 第 8 章第 8.1–8.6 节。通过 `load_sp500_options_straddles()` 读取预先物化的 30 日平值跨式组合，通过 `load_sp500_daily_bars()` 读取标的日线数据，并读取 `config/setup.yaml`。写入 `features/financial.parquet`，并附带 `.digest.json` 元数据文件。 [`04_model_based_features`](04_model_based_features.ipynb) 会在其 walk-forward 折所覆盖的日期范围内读取该文件，并添加由标的波动率模型拟合出的特征。 [`05_evaluation`](05_evaluation.ipynb) 读取其中每一列，并逐折检验它们是否具有预测力。

# %%
"""标普 500 期权：特征工程。"""

import math
from collections import Counter
from datetime import date

import polars as pl
import yaml

from case_studies.sp500_options._underlying_returns import reconcile_underlying_log_returns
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
    families_from_config,
    family_coverage,
    plot_coverage_through_time,
    plot_cross_sectional_dispersion,
    plot_feature_distributions,
    plot_persistence,
    plot_redundancy_clusters,
    plot_timing_contract,
    register_frame,
    trailing_return,
    trailing_volatility,
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_straddles
from utils.paths import display_path, get_case_study_dir

apply_notebook_warning_policy()

CASE_DIR = get_case_study_dir("sp500_options")
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# 正式运行时 `START_DATE` 为 `None`；CI 会将其覆盖为更晚的起始日期以缩短窗口。这里不限制股票数，因为下方的横截面百分位数需要在完整横截面内按日期排名。

# %% tags=["parameters"]
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 每个窗口、阈值、排序列和 null 策略都在 `config/setup.yaml` 中声明并在此绑定，而不是在这里手动填写。下方登记表、D.2 节的预热断言和时序图必须为同一特征族使用相同回看长度；只有这些数值来自同一处，彼此之间才能相互核对。
#
# 其中一项设置专门针对这份数据。跨式组合并非每个交易时段都有报价，因此 252 个交易时段的窗口中，报价数会少于 252；`min_observations_fraction` 规定窗口中至少有多少比例的时段必须有报价，窗口才会生成数值。实际绑定值会在下方打印，C.4 节衡量该设置带来的收益与代价。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FEATURES = setup["features"]
FAMILIES = families_from_config(setup)
WINDOWS = FEATURES["windows"]
LEVEL = FEATURES["thresholds"]
RANKED = FEATURES["ranked"]
METADATA = list(FEATURES["metadata"])
NULL_POLICY = list(FEATURES["null_policy"])
TARGET_DTE = FEATURES["target_dte"]
HOLD_SESSIONS = FEATURES["hold_sessions"]
MIN_OBS = FEATURES["min_observations_fraction"]
PERIODS_PER_YEAR = setup["evaluation"]["periods_per_year"]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])

# 面板的键，也是所有滚动窗口所处的区段。`sec_id` 是证券身份：若同一股票代码被重新分配给另一家公司，就属于不同序列，而不是价格变动。
SEGMENT = ["symbol", "sec_id"]
PANEL_KEY = ["symbol", "instrument_id", "timestamp"]

print(
    f"{len(FAMILIES)} declared families, {TARGET_DTE}-day straddle held ~{HOLD_SESSIONS} sessions"
)
print(f"A trailing window produces a value once {MIN_OBS:.0%} of its sessions carry a quote")
print(f"Holdout starts {HOLDOUT_START}; Section D rebuilds the panel without it")

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 假设认为哪些量应包含信息
#
# 整个案例研究所依赖的量是方差风险溢价：平值隐含波动率减去同一标的的已实现波动率。卖出跨式组合可以收取这项溢价；假设是它平均为正，且在不同股票间分布不均。它按五个期限构建，因为已实现波动率的测量窗口是建模选择，而非既定事实；同时将其表示为差值、比率和 z-score，因为五个波动率点的溢价，对通常报价为 2 的股票与通常报价为 15 的股票含义不同。
#
# 其余特征族用于判断这项溢价是否可实际收取，而不只是报价中存在。合约状态特征族表示成本侧：平值期权的报价价差相对于权利金较宽，价差位于最高十分位的跨式组合，其优势会在入场时耗尽。已实现波动率和标的特征族表示风险侧。质量特征族按构造不用于预测，但仍予以保留，以便看出模型是否依赖它。
#
# 下表就是特征登记表：每个特征族占一行，在 `config/setup.yaml` 中声明，所有必须与之保持一致的内容都从该文件读取。`frame` 列说明特征相对于什么计算——单只股票自身的历史，还是同一交易日所有有报价的股票。这个区别决定了特征可以用于什么。策略会在同一个周五卖出部分跨式组合、而不卖出其他组合，因此只有相对于当日其他有报价股票的排名能够驱动策略；四个百分位列记录的正是这一点。
#
# 每行的 `lag` 列都是零：跨式组合报价和标的收盘价都标记为其产生所在的交易时段，而决策在该时段收盘时作出，因此这里没有任何特征依赖于决策之后才到达的数值。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "inputs", "lookback (bars)", "lag (bars)", "frame"]
)

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入数据与其可观测性
#
# 有两个数据源。跨式组合面板每个股票—交易时段一行，包含 30 日平值跨式组合的中间价、买价、卖价、隐含波动率、汇总希腊值、距到期日天数以及求解器收敛代码。标的面板也按每个股票—交易时段一行记录，包含收盘价、累计调整因子、成交量，以及 `sec_id`——该交易时段内股票代码所对应公司的身份。
#
# 加载标的面板而不只加载跨式组合面板，正是因为需要 `sec_id`。股票代码从一家公司重新分配给另一家公司时，按价格计算出的比率并非收益；`reconcile_underlying_log_returns` 会将其置为 null，而不会让它传入包含该数据的每个窗口。若无法确定某个跨式组合的公司身份，下方连接会明确报错，而不是丢弃该组合。

# %%
straddles = load_sp500_options_straddles()
underlying = load_sp500_daily_bars()
if START_DATE is not None:
    window = pl.lit(START_DATE).str.to_date()
    straddles = straddles.filter(pl.col("timestamp") >= window)
    underlying = underlying.filter(pl.col("timestamp") >= window)

print(f"{len(straddles):,} straddle quotes over {straddles['symbol'].n_unique()} symbols")
print(f"{len(underlying):,} underlying sessions, {underlying['timestamp'].n_unique()} trading days")


# %%
def attach_security_identity(straddle_df: pl.DataFrame, prices_df: pl.DataFrame) -> pl.DataFrame:
    """为每个跨式组合附加同一时点唯一的证券身份。"""
    identity = prices_df.select("timestamp", "symbol", "sec_id")
    duplicate_keys = identity.group_by("timestamp", "symbol").len().filter(pl.col("len") != 1)
    if duplicate_keys.height:
        raise ValueError(
            "Underlying identity map is not unique on (timestamp, symbol): "
            f"{duplicate_keys.height} duplicate keys"
        )
    if identity["sec_id"].null_count():
        raise ValueError("Underlying identity map contains null sec_id values")
    joined = straddle_df.join(identity, on=["timestamp", "symbol"], how="left", validate="m:1")
    if joined["sec_id"].null_count():
        raise ValueError(
            "Straddle rows lack contemporaneous security identity: "
            f"{joined['sec_id'].null_count()} unmapped rows"
        )
    return joined


# %% [markdown]
# <a id="b1-the-session-grid-and-why-every-window-is-counted-on-it"></a>
#
# ### B.1 交易时段网格，以及为何所有窗口都按此计数
#
# 跨式组合面板是稀疏的。将其重新索引到市场自身的交易时段日历上，是本 notebook 唯一的结构性决策：在下方网格上，`shift(5)` 表示 5 个交易时段，`rolling(252)` 表示 252 个交易时段，对每只股票都如此，不受其报价历史影响。若直接按跨式组合行计数则不是这样——本节打印的统计结果展示了代价。
#
# 网格使用的是**市场日历**，而非每只证券自身实际出现的行。此处两者仅在少数行上不同，但差异出现在关键方向：若某证券在一段时间内缺席（例如停牌，或股票代码在公司行动后重新出现），其相邻两行就不代表相邻的交易时段；本节正是要填补这一缺口。根据日历构建时间范围，并将证券数据左连接到该日历上，可以明确表示缺席；因此，跨越缺口的收益会是 null，而不会静默跨过该间隔。

# %%
STRADDLE_COLUMNS = [
    "instrument_id",
    "instr_mid",
    "instr_bid",
    "instr_ask",
    "instr_rel_spread",
    "instr_pct_of_S",
    "instr_dte",
    "instr_delta",
    "instr_gamma",
    "instr_theta",
    "instr_vega",
    "iv_atm",
    "call_iv",
    "put_iv",
    "call_convergence",
    "put_convergence",
    "qc_any_estimated_iv",
    "underlying_price",
]
quotes = attach_security_identity(straddles, underlying).select(
    ["timestamp", *SEGMENT, *STRADDLE_COLUMNS]
)


# %%
def session_grid(prices: pl.DataFrame) -> pl.DataFrame:
    """每个证券身份各自活跃区段内的所有市场交易时段。

    日历是任一证券有交易的所有交易时段的并集，而非该证券自身实际出现的行；因此，某证券缺席一段时间时，这些交易时段会作为无价格的行补回，避免窗口跨过缺席区间闭合。
    """
    calendar = prices.select("timestamp").unique().sort("timestamp")
    return (
        prices.group_by(SEGMENT)
        .agg(pl.col("timestamp").min().alias("_first"), pl.col("timestamp").max().alias("_last"))
        .join(calendar, how="cross")
        .filter(pl.col("timestamp").is_between(pl.col("_first"), pl.col("_last")))
        .select(["timestamp", *SEGMENT])
        .sort([*SEGMENT, "timestamp"])
    )


# %%
panel = (
    session_grid(underlying)
    .join(
        underlying.select(["timestamp", *SEGMENT, "close", "adj_factor", "volume"]),
        on=["timestamp", *SEGMENT],
        how="left",
    )
    .join(quotes, on=["timestamp", *SEGMENT], how="left")
    .sort([*SEGMENT, "timestamp"])
)
QUOTED = pl.col("instrument_id").is_not_null()

# %%
WIDEST = WINDOWS["iv_momentum"][-1]
on_rows = (
    straddles.select(["timestamp", "symbol", "strike", "expiration"])
    .join(underlying.select(["timestamp", *SEGMENT]), on=["timestamp", "symbol"])
    .join(
        panel.with_columns(pl.col("timestamp").rank("dense").alias("session")).select(
            "timestamp", *SEGMENT, "session"
        ),
        on=["timestamp", *SEGMENT],
    )
    .sort([*SEGMENT, "timestamp"])
    .with_columns(
        (pl.col("session") - pl.col("session").shift(WIDEST).over(SEGMENT)).alias("spanned"),
        (pl.col("session") - pl.col("session").shift(1).over(SEGMENT) == 1).alias("adjacent"),
        (
            (pl.col("strike") == pl.col("strike").shift(1).over(SEGMENT))
            & (pl.col("expiration") == pl.col("expiration").shift(1).over(SEGMENT))
        ).alias("same_contract"),
    )
)
spanned = on_rows.drop_nulls("spanned")
off_grid = spanned.filter(pl.col("spanned") != WIDEST)
pairs = on_rows.drop_nulls("adjacent")

# 标的面板采用同样的统计；C.1 节按要求每个观测都存在的方式据此计数窗口：一段连续缺失指网格上连续多个交易时段内，该证券都没有收盘价。
absent = pl.col("close").is_null()
underlying_gaps = panel.select(
    absent.sum().alias("sessions"),
    (absent & ~absent.shift(1, fill_value=False).over(SEGMENT)).sum().alias("runs"),
).row(0, named=True)

# %%
print(f"{len(panel):,} session rows, {panel.filter(QUOTED).height:,} of them quoted")
print(
    f"consecutive quotes one session apart: {pairs['adjacent'].mean():.1%}; "
    f"on the same strike and expiration: {pairs['same_contract'].mean():.1%}"
)
print(
    f"a {WIDEST}-row shift on the straddle rows alone spans something other than {WIDEST} "
    f"sessions on {off_grid.height:,} of {spanned.height:,} rows "
    f"({off_grid.height / spanned.height:.1%}), up to {spanned['spanned'].max()} sessions"
)
print(
    f"the underlying carries no close on {underlying_gaps['sessions']:,} grid sessions, "
    f"in {underlying_gaps['runs']:,} runs"
)

# %% [markdown]
# <a id="c-feature-construction-one-subsection-per-family"></a>
#
# ## C. 特征构建：每个特征族单独一节
#
# <a id="c1-underlying-returns-and-realized-volatility"></a>
#
# ### C.1 标的收益与已实现波动率
#
# 标的面板是稠密的——B.1 节统计它在网格上缺少收盘价的交易时段及其连续缺失区段——因此这些窗口要求每个观测都存在，与 C.4 节的跨式组合窗口不同。共享原语 `trailing_return` 和 `trailing_volatility` 按 `sec_id` 分段调用，确保收益或波动率都不会跨越证券身份变化。已实现波动率是方差风险溢价的已实现一侧，并使用 `rv_` 前缀，而非原语默认的 `vol_` 名称，因为后续阶段都读取这一命名。


# %%
def underlying_features(df: pl.DataFrame) -> pl.DataFrame:
    """同一证券身份内的调整后收益、已实现波动率和相对成交量。"""
    df = reconcile_underlying_log_returns(df)
    volume_window = WINDOWS["volume_zscore"]
    mean = pl.col("volume").rolling_mean(volume_window).over(SEGMENT)
    std = pl.col("volume").rolling_std(volume_window).over(SEGMENT)
    return df.with_columns(
        *[
            trailing_return("adjusted_close", w, SEGMENT).alias(f"ret_{w}d")
            for w in WINDOWS["underlying_return"]
        ],
        *[
            trailing_volatility(
                "clean_log_return", w, SEGMENT, periods_per_year=PERIODS_PER_YEAR
            ).alias(f"rv_{w}d")
            for w in WINDOWS["realized_volatility"]
        ],
        ((pl.col("volume") - mean) / std.clip(lower_bound=EPS)).alias("volume_zscore"),
    )


# %% [markdown]
# <a id="c2-instrument-state"></a>
#
# ### C.2 合约状态
#
# 跨式组合的成本及其敞口情况。`theta_vega_ratio` 表示每单位波动率敞口对应的时间衰减——即头寸承担风险所获得的收益；其分母下限采用配置的 `vega_floor`，而非共享数值保护阈值，因为千分之一的 vega 是真实报价，在这种情况下该比率确实无法解读。
#
# `instr_ret_1d` 和 `instr_ret_5d` **并非任何人实际持有过的收益**。30 日平值跨式组合每个交易时段都会重新选择；B.1 节的统计显示，连续两次报价对应相同执行价和到期日的情况不到三分之一。因此，`instr_mid` 的变化反映的是滚动合成合约的价格变化。保留这一列是因为其价格水平反映期权市场为方差收取的价格；此处明确说明它不是后续阶段读取的盈亏。


# %%
def instrument_features(df: pl.DataFrame) -> pl.DataFrame:
    """当前交易跨式组合的成本、敞口和价格变动。"""
    mid = pl.col("instr_mid")
    return df.with_columns(
        (pl.col("instr_theta") / pl.col("instr_vega").clip(lower_bound=LEVEL["vega_floor"])).alias(
            "theta_vega_ratio"
        ),
        (pl.col("instr_dte") / TARGET_DTE).alias("dte_normalized"),
        pl.col("instr_delta").abs().alias("abs_net_delta"),
        *[
            (mid / mid.shift(w).over(SEGMENT).clip(lower_bound=EPS) - 1).alias(f"instr_ret_{w}d")
            for w in WINDOWS["instrument_return"]
        ],
    )


# %% [markdown]
# <a id="c3-the-variance-risk-premium-and-the-surface-level"></a>
#
# ### C.3 方差风险溢价与曲面水平
#
# 在每个已实现波动率期限上，溢价都按同一尺度计算为隐含波动率减去已实现波动率，因为二者均为年化波动率。比率以乘法形式表示同一差异，并使用配置的 `realized_volatility_floor` 作为下限：否则，在参考窗口内标的完全没有变动的股票会导致除以零，并主导所有排名。
#
# `iv_skew_atm` 是相同执行价下看涨期权隐含波动率减去看跌期权隐含波动率。对于真正平值的期权对，看涨-看跌平价关系会约束二者一致，因此该指标衡量的是两条腿剩余的分歧；它既是报价质量信号，也是曲面信号。


# %%
def premium_features(df: pl.DataFrame) -> pl.DataFrame:
    """每个已实现波动率期限上的隐含波动率减去已实现波动率。"""
    reference = WINDOWS["vrp_reference"]
    return df.with_columns(
        *[(pl.col("iv_atm") - pl.col(f"rv_{w}d")).alias(f"vrp_{w}d") for w in WINDOWS["vrp"]],
        (
            pl.col("iv_atm")
            / pl.col(f"rv_{reference}d").clip(lower_bound=LEVEL["realized_volatility_floor"])
        ).alias("iv_rv_ratio"),
        (pl.col("call_iv") - pl.col("put_iv")).alias("iv_skew_atm"),
    )


# %% [markdown]
# <a id="c4-surface-and-premium-dynamics"></a>
#
# ### C.4 曲面与权利金动态
#
# 隐含波动率与权利金相对于各自近期历史处在什么位置，以及二者变动了多远。两个 z-score 都采用滚动计算：每行的均值和标准差只来自该行自身过去的数据，因此不会跨整个样本估计。
#
# 滚动 z-score 用最近 *n* 个交易时段的均值与标准差进行标准化，因此它表达的是今天的水平对该股票而言有多异常，而非水平本身有多高。共享原语要求窗口内每个交易时段都有数值才返回结果；这适用于密集的价格序列，却不适用于此处：若一只股票五个交易时段中只有四个有跨式组合报价，那么整个样本里都不会出现完整的 252 时段窗口。因此，下方在本地定义 `session_zscore`。它使用相同的滚动均值和离散度，并以相同方式防范离散度为零；此外，还规定窗口内必须有多少个交易时段确实有报价。
#
# 这个最低观测数由 `min_observations_fraction` 设置，紧接着的单元格会衡量该比例带来的取舍。若要求整个窗口都有报价，最长窗口 z-score 几乎在所有有报价的行上都无法定义；配置的规则则能恢复其中大多数。代价是可比性下降：同一窗口上由不同数量观测计算出的两个 z-score 并非完全相同的统计量，而下游并不知道自己拿到的是哪一种。


# %%
def min_observations(window: int) -> int:
    """每个窗口至少必须包含的有报价交易时段数，满足后才生成数值。

    向上取整：配置比例是下限，四舍五入到最近整数会接受低于该下限的窗口——63 个交易时段的 80% 为 50.4，而 50/63 仅为 79.4%。
    """
    return max(2, math.ceil(window * MIN_OBS))


def session_zscore(column: str, window: int) -> pl.Expr:
    """按过去 *window* 个交易时段进行标准化，不论其中实际有多少时段有报价。"""
    observations = min_observations(window)
    mean = pl.col(column).rolling_mean(window, min_samples=observations).over(SEGMENT)
    std = pl.col(column).rolling_std(window, min_samples=observations).over(SEGMENT)
    return (pl.col(column) - mean) / std.clip(lower_bound=EPS)


# %% [markdown]
# 最长回看窗口的 z-score 受该规则影响最大，因此应据此衡量规则：分别计算两项要求下，有报价的行中实际产生数值的比例。

# %%
LONGEST = WINDOWS["iv_zscore"][-1]
strict_mean = pl.col("iv_atm").rolling_mean(LONGEST, min_samples=LONGEST).over(SEGMENT)
strict_std = pl.col("iv_atm").rolling_std(LONGEST, min_samples=LONGEST).over(SEGMENT)
defined = (
    panel.with_columns(
        ((pl.col("iv_atm") - strict_mean) / strict_std.clip(lower_bound=EPS)).alias("_every"),
        session_zscore("iv_atm", LONGEST).alias("_configured"),
    )
    .filter(QUOTED)
    .select(
        pl.col("_every").is_not_null().mean().alias("every"),
        pl.col("_configured").is_not_null().mean().alias("configured"),
    )
    .row(0, named=True)
)
print(
    f"the {LONGEST}-session z-score is defined on {defined['every']:.1%} of quoted rows when every "
    f"session in the window must carry a quote, and on {defined['configured']:.1%} when "
    f"{min_observations(LONGEST)} of them must"
)


# %%
def dynamics_features(df: pl.DataFrame) -> pl.DataFrame:
    """曲面与权利金的滚动 z-score 和变化量。"""
    reference = f"vrp_{WINDOWS['vrp_reference']}d"
    implied, cost = pl.col("iv_atm"), pl.col("instr_pct_of_S")
    momentum = WINDOWS["instrument_cost_momentum"]
    return df.with_columns(
        *[session_zscore("iv_atm", w).alias(f"iv_atm_z_{w}") for w in WINDOWS["iv_zscore"]],
        session_zscore(reference, WINDOWS["vrp_zscore"]).alias(
            f"vrp_zscore_{WINDOWS['vrp_zscore']}"
        ),
        *[
            (implied - implied.shift(w).over(SEGMENT)).alias(f"iv_mom_{w}d")
            for w in WINDOWS["iv_momentum"]
        ],
        *[
            (pl.col(reference) - pl.col(reference).shift(w).over(SEGMENT)).alias(f"vrp_mom_{w}d")
            for w in WINDOWS["vrp_momentum"]
        ],
        (cost - cost.shift(momentum).over(SEGMENT)).alias(f"instr_cost_mom_{momentum}d"),
    )


# %% [markdown]
# <a id="c5-quality-controls-the-null-policy-and-cross-sectional-standing"></a>
#
# ### C.5 质量控制、null 策略与横截面排序
#
# 两个质量列是对求解器自身收敛代码的指示变量。它们用于控制：依赖这些列的模型读取的是定价引擎状态，而非市场信息。
#
# null 策略仅在此应用一次，并由此定义可交易集合：某行只要有报价，且能在参考期限上测量本研究关注的权利金溢价，就予以保留。不要求其他条件。某行缺少某项特征时，该特征在该行保留为 null；若删掉整行，就等于把某个条件特征是否可用变成股票池筛选条件——而这里恰好有一项会产生这种影响。下方会量化其代价：若某股票的报价以短于 10 个交易时段的间隔成簇出现，就永远找不到向前 10 个时段的报价可作比较；因此若也要求 `iv_mom_10d` 非空，就会删掉该股票，而不是只将其中一列置为 null。
#
# 百分位数在应用策略**之后**计算，因为百分位数属于决策时实际参与排名的横截面；已删除的行不属于该横截面。


# %%
def tradable_features(df: pl.DataFrame) -> pl.DataFrame:
    """依次应用质量控制、唯一的 null 策略，并计算决策日内的相对排名。"""
    converged = (pl.col("call_convergence") == "Converged") & (
        pl.col("put_convergence") == "Converged"
    )
    return (
        df.with_columns(converged.cast(pl.Float64).alias("qc_both_converged"))
        .filter(QUOTED)
        .drop_nulls(subset=NULL_POLICY)
        .with_columns(
            cross_sectional_percentile(source, "timestamp").alias(name)
            for source, name in RANKED.items()
        )
    )


# %% [markdown]
# 这些小节组合成两个函数，而不是一个。`build_grid` 在交易时段网格上计算所有内容，D.2 节审计的就是这个数据框，因为只有先按交易时段、再截取可交易集合，按行计算的预热长度才等同于按交易时段计算。`build_features` 再添加筛选和百分位数；D.3 节会在较短面板上重新运行它。运算顺序有一处依赖关系：溢价特征需要已实现波动率，动态特征需要溢价。


# %%
def build_grid(df: pl.DataFrame) -> pl.DataFrame:
    """每个滚动特征族均基于每个证券—交易时段一行的数据计算。"""
    return (
        df.pipe(underlying_features)
        .pipe(instrument_features)
        .pipe(premium_features)
        .pipe(dynamics_features)
    )


def build_features(df: pl.DataFrame) -> pl.DataFrame:
    """可交易特征矩阵：在网格上计算，再筛出有报价且完成预热的行，最后进行横截面排序。"""
    return build_grid(df).pipe(tradable_features)


# %%
grid = build_grid(panel)
built = tradable_features(grid)
FEATURE_COLUMNS = [
    # 合约状态
    "instr_rel_spread", "instr_pct_of_S", "instr_dte", "dte_normalized", "instr_delta",
    "abs_net_delta", "instr_gamma", "instr_theta", "instr_vega", "theta_vega_ratio",
    "instr_ret_1d", "instr_ret_5d",
    # 曲面水平与动态
    "iv_atm", "call_iv", "put_iv", "iv_skew_atm", "iv_atm_z_63", "iv_atm_z_252",
    "iv_mom_5d", "iv_mom_10d", "iv_mom_21d",
    # 方差风险溢价
    "vrp_5d", "vrp_10d", "vrp_21d", "vrp_42d", "vrp_63d", "iv_rv_ratio", "vrp_zscore_252",
    "vrp_mom_5d", "vrp_mom_10d", "instr_cost_mom_5d",
    # 已实现波动率、横截面相对排名、标的特征与质量控制
    "rv_5d", "rv_10d", "rv_21d", "rv_42d", "rv_63d",
    "vrp_21d_pctl", "iv_atm_pctl", "spread_pctl", "iv_rv_ratio_pctl",
    "ret_1d", "ret_5d", "ret_10d", "ret_21d", "volume_zscore",
    "qc_both_converged", "qc_any_estimated_iv",
]  # fmt: skip
stricter = grid.filter(QUOTED).drop_nulls(subset=[*NULL_POLICY, "iv_mom_10d"])
print(f"{len(grid):,} security-sessions on the grid, {len(built):,} of them tradable")
print(f"{len(FEATURE_COLUMNS)} features declared across {len(FAMILIES)} register families")
print(
    f"requiring iv_mom_10d as well would leave {stricter['symbol'].n_unique()} of the "
    f"{built['symbol'].n_unique()} symbols the null policy keeps"
)

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时序约定
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 各类构造读取什么
#
# 上文包含四类运算。**滚动**窗口——已实现波动率、相对成交量和两组 z-score——在当前行结束，并在同一证券身份内向前读取固定数量的**交易时段**。**移位**读取同一序列中固定数量交易时段之前的行；若该时段没有报价，结果为 null。**同期**关系——各期限的溢价、比率、偏度及希腊值比率——只读取同一股票在同一交易时段的数据，不读取其他日期。**横截面**统计量——四个百分位数——通过 `.over("timestamp")` 计算，因此读取该日所有可交易股票，不读取之前或之后的日期。
#
# 这四类运算都不涉及拟合：这里没有任何边界、缩放器或编码器先估计参数再将其应用于每一行。D.2 节检查窗口，D.3 节一次性检查上述四类运算。
#
# <a id="f4-the-timing-contract-the-register-declares"></a>
#
# ### F4. 登记表声明的时序约定
#
# 每根横条从决策时点向左延伸至该特征族读取的最早交易时段，因此横条长度就是回看长度。若横条右端未到决策线，说明该特征族在决策时使用的最新输入已经过时；这里没有任何一根横条如此。

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="NYSE sessions",
    title="Two families reach back a year, and none reads past the decision",
    subtitle="Register lookback per family; a gap at the right edge is a lag",
    alt=(
        "Horizontal bars, one per feature family, each extending leftward from the decision line "
        "by that family's lookback: 252 sessions for surface dynamics and the variance risk "
        "premium, 63 for realized volatility, 21 for the underlying family and for the "
        "cross-sectional percentiles, and five for instrument state. The surface-level and "
        "quality families read only the current session and so are drawn with no bar at all. "
        "Every bar reaches the decision line, so none of them is drawn with a gap at its "
        "right-hand end."
    ),
)

# %% [markdown]
# <a id="d2-warmup"></a>
#
# ### D.2 预热
#
# 该审计将每列开头的 null 数量与其窗口跨度对应的交易时段数核对；如果窗口填满之前某列已经有数值，就会报错。z-score 按最小观测数而非完整窗口长度来检查，因为达到配置规则允许产生数值的第一个交易时段即可。

# %%
warmup_audit(
    grid,
    {
        "ret_21d": WINDOWS["underlying_return"][-1],
        "rv_63d": WINDOWS["realized_volatility"][-1],
        "volume_zscore": WINDOWS["volume_zscore"],
        "instr_ret_5d": WINDOWS["instrument_return"][-1],
        "iv_mom_21d": WINDOWS["iv_momentum"][-1],
        "vrp_mom_10d": WINDOWS["vrp_momentum"][-1],
        "iv_atm_z_63": min_observations(WINDOWS["iv_zscore"][0]),
        "iv_atm_z_252": min_observations(WINDOWS["iv_zscore"][1]),
        "vrp_zscore_252": min_observations(WINDOWS["vrp_zscore"]),
    },
    entity=SEGMENT,
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 剔除留出期不会改变任何结果
#
# 滚动统计量和日期内统计量有一个值得直接检验的性质：在留出期之前截断的面板上重新计算后，两份面板共有的行应得到相同数值。若某参数在整列上拟合，则做不到这一点，因为截断该列会改变拟合参数，进而改变应用该参数的每一行。比较两次构建结果可一次检验所有输出列，不依赖于是否有人标记出拟合参数的变换。一侧为数值、另一侧为 null，也计为差异。

# %%
seal = assert_values_agree(
    built.filter(pl.col("timestamp") < HOLDOUT_START),
    build_features(panel.filter(pl.col("timestamp") < HOLDOUT_START)),
    columns=FEATURE_COLUMNS,
    keys=PANEL_KEY,
)
seal.filter(pl.col("column").is_in(["vrp_zscore_252", "vrp_21d_pctl", "rv_63d"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 矩阵组装与覆盖率
#
# 面板键由 `symbol` + `instrument_id` + `timestamp` 组成。`instrument_id` 标识在该股票上构建的是哪种合约；这里每行只有一个值，因为每个股票—交易时段只物化一种合约：30 日平值跨式组合。将它纳入键中，使以后每只股票物化多种合约（例如不同到期日或不同平值程度）的案例研究也能使用相同的矩阵键，而无需另建模式。
#
# 两个加载器提供或构建过程需要的九列会被排除，每列各有排除原因，列表如下方所示。其下的断言负责确保列表完整：若构建过程中新增了列却未登记，就会在此处报错，而不会悄然进入 parquet。
#
# 另外还会写入四列**非特征列**，并在 `config/setup.yaml::features.metadata` 中声明：标的价格，以及跨式组合的中间价、买价和卖价。保留这些列是为了将某行的特征值与其报价价格对应起来。它们不参与建模：`05_evaluation` 和共享的建模加载器都会按这些确切名称将它们从特征列表中剔除。

# %%
EXCLUDED = {
    "sec_id": "the segment the windows were counted within, not a model input",
    "close": "the unadjusted quote, superseded by adjusted_close",
    "adjusted_close": "a contemporaneous price beside a label derived from the same series",
    "adj_factor": "the cumulative corporate-action factor, an input to the adjustment",
    "identity_boundary": "a flag on the input series, consumed by the return construction",
    "clean_log_return": "the intermediate the realized-volatility family standardizes",
    "volume": "a raw level across symbols of very different size, shipped as its z-score",
    "call_convergence": "a solver status string, summarized by qc_both_converged",
    "put_convergence": "a solver status string, summarized by qc_both_converged",
}

# %%
accounted = {*PANEL_KEY, *FEATURE_COLUMNS, *METADATA, *EXCLUDED}
assert set(built.columns) == accounted, f"unaccounted columns: {set(built.columns) ^ accounted}"
features = built.select([*PANEL_KEY, *FEATURE_COLUMNS, *METADATA]).sort(PANEL_KEY)
assert features.select(PANEL_KEY).is_duplicated().sum() == 0, "duplicate panel key"
assignment = assign_families(FEATURE_COLUMNS, FAMILIES)
register_frame(FAMILIES, FEATURE_COLUMNS).select(["family", "columns", "role", "representation"])

# %% [markdown] tags=["results"]
# 矩阵包含 **47 个特征**、**354,265 行**和 **620 个股票代码**，时间范围为 **2017-02-02** 至 **2021-12-31**。构建该矩阵所用的交易时段网格共有 **635,727** 行；其中 **281,462** 行要么没有报价，要么处于 null 策略的预热期内。越过 **2018-01-03** 的预热边界后，任何月份覆盖率最低的特征族为曲面动态特征，在 **2020 年 4 月**覆盖率仅为 **0.494**：252 个交易时段的窗口需有 202 个交易时段提供报价，而当年春季股票池换手剧烈，导致所需报价约有一半缺失。

# %% [markdown]
# 下方预热边界从面板首个交易时段起，按登记表声明的最长回看窗口向前计数；它是声明出的数字，不是从特征值中观察出来的日期。

# %%
SESSIONS = panel["timestamp"].unique().sort()
WARMUP_END = SESSIONS[max(f.lookback for f in FAMILIES)]
coverage = family_coverage(features, assignment, every="1mo")
floor = coverage.filter(pl.col("timestamp") >= WARMUP_END)
thinnest = min(floor[c].min() for c in set(assignment.values()))
print(
    f"{len(FEATURE_COLUMNS)} features, {len(features):,} rows, {features['symbol'].n_unique()} symbols"
)
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}, warmup ends {WARMUP_END}")
print(f"{len(grid) - len(built):,} grid rows were unquoted or inside the null policy's warmup")
print(f"thinnest family-month past warmup {thinnest:.3f}")

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 随时间变化的覆盖率
#
# 查看该图时应看虚线右侧。左侧都是面板最长窗口首次填满之前的区域，因此那里较低的数值不能说明数据本身有问题——这正是绘制该边界的目的。
#
# 越过边界后，有四个特征族按构造在所有位置都完整：它们读取的是稠密的标的行情，或当前报价本身。已实现波动率也会在自身窗口填满后加入。仍不完整的三个特征族都要求跨式组合在某个特定的更早交易时段有报价；它们一起变稀疏，是因为同一股票池轮换同时造成三者缺失。

# %%
plot_coverage_through_time(
    coverage,
    warmup_boundary=WARMUP_END,
    title="Past the warmup, April 2020 is the worst month for every family that thins",
    subtitle="Monthly non-null share per feature family",
    alt=(
        "Line chart of non-null share by feature family by month, on a y-axis running from about "
        "0.47 to one, with a dashed vertical line at the start of 2018 marking the end of the "
        "warmup. The cross-sectional, quality, surface-level and underlying families sit flat at "
        "one for the whole sample. Realized volatility starts at about 0.6 and climbs to one "
        "within the first half of 2017, then stays there. To the left of the warmup line the "
        "variance-risk-premium and surface-dynamics families are still filling their longest "
        "windows and run at their lowest values of the whole chart, about 0.57 and 0.48. Past "
        "the warmup line, instrument state runs near 0.97, the variance-risk-premium family near "
        "0.90, and surface dynamics is the lowest line throughout, rising from about 0.73 in "
        "early 2018 to about 0.8 by 2019. All three dip sharply in April 2020 - to 0.945, 0.824 "
        "and 0.494 - which is the lowest each of them reaches after the warmup, and all three "
        "recover over the following year without regaining their 2019 level."
    ),
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征表现
#
# 四项性质决定该矩阵是否可用：每个特征的数值尺度、横截面差异是否足以进行排序、不同列在多大程度上重复同一种排序，以及特征值能持续多久。`05_evaluation` 会逐折检验矩阵中的特征是否具有预测力。
#
# <a id="f2-the-premium-family-in-every-form-it-is-carried"></a>
#
# ### F2. 溢价特征族的各种形式

# %%
plot_feature_distributions(
    features,
    ["vrp_21d", "vrp_63d", "iv_rv_ratio", "vrp_zscore_252", "vrp_mom_5d", "vrp_21d_pctl"],
    title="The same premium is peaked, bell-shaped or flat by representation",
    subtitle="Premium family over every row in the matrix, display tails clipped",
    alt=(
        "Six histograms in two rows. The 21-session and 63-session premiums and the five-session "
        "premium change are all very sharply peaked just above zero with a long thin tail to the "
        "left and almost none to the right. The implied-to-realized ratio below them is a broad "
        "asymmetric hump peaking a little above one and running from about 0.4 to 2.6, and the "
        "252-session z-score is a broad bell centred near zero and skewed left, spanning about "
        "minus four to two. The percentile is flat across its whole zero-to-100 range, with a "
        "single narrow notch at the middle."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 横截面离散度随时间的变化
#
# 横截面策略需要不同股票之间存在差异。如果某日的波动范围收窄至零，无论溢价的平均水平如何，都没有可供排序的对象。

# %%
plot_cross_sectional_dispersion(
    features,
    "vrp_21d",
    every="1mo",
    title="April 2020 is the one month the interdecile band sat below zero",
    subtitle="Interdecile band of the 21-session premium, by month",
    alt=(
        "Shaded band of the 10th to 90th percentile of the 21-session premium by month, with the "
        "median drawn through it. The median sits between zero and 0.05 for almost the whole "
        "sample and the band is roughly plus or minus 0.1 wide, never narrowing to nothing. In "
        "April 2020 the median falls to about minus 0.32 and the band drops with it, its upper "
        "edge reaching about minus 0.08 and its lower edge about minus 0.7 - the only month in "
        "which the whole band lies below zero. Both recover by late 2020."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 冗余结构
#
# 两个特征若几乎以相同方式排列面板，彼此增加的信息就很少。对二者拟合无惩罚线性模型，会把共享贡献拆分到两个系数上，导致这些系数在不同折之间不稳定——每个系数都可能大幅变动，而两者的联合效应几乎不变。系数惩罚可以减轻这一问题，树模型遇到的问题形式不同，但无论哪种情况，第二列提供的信息都少于它单独存在时看起来的那么多。本 notebook 通过特征分组，在拟合任何模型前将这一点显示出来。
#
# 每列先替换为其秩，再对这些秩两两计算相关性——即 Spearman 相关——并按距离 $1 - |\rho|$ 对特征聚类，因此强负相关与强正相关会被视为相同信息。虚线是聚类截断线，位置对应副标题中声明的秩相关阈值；在该线右侧已合并的每个分支都属于同一组。
#
# 阅读树状图前，需要了解这项估计的两个性质。秩是在跨股票、跨日期汇总的行上计算，而非每个交易日内部计算；因此，两个特征可能因为以相同方式区分股票、因为它们随时间同步变动，或两者兼有而被归入同一组。这适合回答矩阵是否重复携带某一列的问题，但不同于“它们是否在同一个周五以相同方式排列股票”的问题。另一个性质是，计算使用固定的随机行样本，而非全部数据，因为两两相关计算量随列数平方增长；样本使用固定随机种子抽取，因此每次运行得到相同树状图。
#
# 本节的产出就是这些分组。之后，`05_evaluation` 会对通过筛选的特征在留出期之前的日期上另行计算汇总 Spearman 相关，并在输出最强相关对之前，统计超过同一阈值的配对数。

# %%
CUT = 0.7
clusters = plot_redundancy_clusters(
    features,
    FEATURE_COLUMNS,
    cut=CUT,
    title="The premium sits apart from its own two inputs",
    subtitle=r"Average linkage on $1 - |\rho_s|$, cut drawn at $|\rho_s| = 0.7$",
    alt=(
        "Dendrogram of every feature in the matrix. The largest cluster below the cut holds ten "
        "columns and mixes the two things the premium is the difference of: the three implied "
        "volatilities and the implied-volatility percentile join the four longer realized-"
        "volatility windows, together with the straddle's premium as a share of spot and the "
        "theta-vega ratio. The premium columns themselves sit in a separate branch, where the "
        "42-session and 63-session premiums pair off and the 21-session premium joins the ratio, "
        "the z-score and their percentiles. The momentum columns form a third branch. The "
        "straddle's relative spread and its percentile pair off tightly with each other and with "
        "nothing else, and that pair, the two quality controls and the skew all attach to the "
        "rest of the tree only near the root."
    ),
)

# %% [markdown] tags=["results"]
# 在 $|\rho_s| = 0.7$ 处截断冗余树后，**47** 列分为 **26 个簇**，其中只有 **8 个簇**包含多个成员。最大簇有 **10 列**：隐含波动率与已实现波动率形成同一种排序；溢价（即二者之差）则位于另一个簇，是该矩阵中尚未由波动率水平承载的信息。

# %%
sizes = Counter(clusters.values())
print(f"{len(sizes)} clusters over {len(FEATURE_COLUMNS)} features at cut {CUT}")
print(
    f"{sum(1 for n in sizes.values() if n > 1)} of them hold more than one column, "
    f"the largest {max(sizes.values())}"
)

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排名稳定性
#
# 右侧面板比较相邻**决策日**的排名顺序；`config/setup.yaml` 将决策日设为每周周五收盘。左侧计算的是特征本身的自相关，而非收益的自相关，时滞延伸到持有期的两倍：若某特征在头寸平仓前已衰减，无论它在计算当日的预测能力多强，都无法支持这一交易频率。自相关按股票分别在相隔恰好一个时滞的日期配对计算，再取跨股票中位数，并按股票进行 bootstrap 区间估计；若将所有股票—日期配对合并计算，只要各股票的水平不同，相关性就可能偏高，无论任何单只股票是否具有持续性。

# %%
DECISION_DATES = (
    features.group_by(pl.col("timestamp").dt.truncate("1w"))
    .agg(pl.col("timestamp").max().alias("decision"))["decision"]
    .sort()
    .to_list()
)

plot_persistence(
    features,
    ["vrp_21d", "vrp_zscore_252", "iv_atm", "rv_21d", "instr_rel_spread"],
    entity="symbol",
    max_lag=2 * HOLD_SESSIONS,
    decision_dates=DECISION_DATES,
    title="The premium decays to zero inside the holding period; the levels do not",
    subtitle=f"Median over symbols to {2 * HOLD_SESSIONS} sessions",
    alt=(
        "Two panels. On the left, autocorrelation against lag. The 21-session premium and its "
        "252-session z-score both start near 0.94 at lag one and fall almost on top of each "
        "other in a near-straight line, crossing zero at lag 20 and lag 18 respectively, reaching "
        "about minus 0.14 near lag 25 and coming back to about minus 0.06 by lag 42. Implied "
        "volatility and "
        "21-session realized volatility start slightly higher, near 0.97, and decay far more "
        "slowly, still at 0.35 and 0.20 at lag 42 and never crossing zero. The relative spread "
        "starts much lower, at about 0.51, and flattens near 0.19. The bootstrap ribbons are "
        "narrow throughout. On the right, the cross-sectional rank correlation between "
        "consecutive weekly decisions puts implied volatility highest at 0.95 and realized "
        "volatility next at 0.90, the premium and its z-score together near 0.69, and the "
        "relative spread lowest at 0.51."
    ),
)

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 输出
#
# parquet 文件旁会写入一个配套文件，记录其数值的摘要哈希、行数、键列以及构建来源的摘要哈希。本阶段不读取上游案例研究制品，因此配套文件只记录两个加载面板的摘要，且各自仅涵盖实际使用的列和时间窗口——这就能回答“这些值采用了哪个版本的市场数据”。摘要基于内容而非文件字节计算，因此行顺序和 parquet 元数据不会影响它，任何特征值变化都会改变它。

# %%
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=PANEL_KEY,
    written_by="case_studies/sp500_options/03_financial_features.py",
    inputs={
        "load_sp500_options_straddles": value_digest(quotes),
        "load_sp500_daily_bars": value_digest(
            underlying.select(["timestamp", *SEGMENT, "close", "adj_factor", "volume"])
        ),
    },
)
print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')}, digest {record['digest']}")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵包含什么、缺失应如何解释
#
# 关于本阶段刚写入的文件有两个问题。第一个是各列包含什么——null 值、恰好为零的比例、极端值与主体相差多远，以及是否有常数列。跨过某个阈值需要解释，但单凭这一点不能得出结论。
#
# 第二个问题无法通过 null 计数回答。**覆盖率以标签声明的键为参照，而不是以矩阵实际包含的行为参照。** 一条 `(symbol, instrument_id,
# timestamp)` 有标签却没有特征行，就没有模型可以对其打分；在任何模型拟合之前，它就会同时从所有特征族中丢失。
#
# 有两种机制决定该矩阵允许缺失到什么程度；二者是同一个窗口在标的生命周期不同位置的表现。null 策略要求 `vrp_21d` 和
# `rv_21d` 都填满后才保留该行，因此样本开头会损失 21 个交易时段的参考窗口。**标的报价历史中断也会再次造成损失**：窗口无法跨越缺口，因此策略会在缺口后重新预热，缺失落在标的自身区段内部而非其之前。两处缺失预算都是 21 个交易时段，可与下方表格对照；若内部缺失区段长于该窗口，就说明情况并非简单的重新预热。

# %%
# `labels/` 目录还包含合约往返数据和对冲路径，它们是标签的输入而非标签本身；因此股票池根据已声明的标签名称构建，而不是根据目录中碰巧存在的文件构建。
DECLARED_LABELS = [setup["labels"]["primary"], *setup["labels"]["variants"]]
LEADING_BUDGET = FEATURES["windows"]["vrp_reference"]
print(f"leading budget {LEADING_BUDGET} sessions = the {NULL_POLICY} null policy filling")

report = quality_report(
    features,
    name="financial features",
    key_columns=PANEL_KEY,
    expected=label_universe(CASE_DIR, labels=DECLARED_LABELS, keys=PANEL_KEY),
    keys=PANEL_KEY,
    entity=["symbol", "instrument_id"],
    session="timestamp",
    expected_missing={
        "leading": (LEADING_BUDGET, f"the {NULL_POLICY} null policy filling"),
        "interior": (LEADING_BUDGET, "the null policy refilling after a break in quoted history"),
        "absent": (None, f"never {LEADING_BUDGET} quoted sessions to fill the null policy on"),
    },
)
render_quality_report(report)

# %% [markdown]
# “内部缺失”声明表示这些键之前存在一段缺口，而 `absent` 表示标的从未有过相应交易时段。表格本身看不出二者，因此需要用矩阵自身的行来核验：统计本阶段在该键特征本应读取的窗口中实际有多少行；若行数少于策略要求的数量，该特征就不可能被构建出来。

# %%
sessions = features.select("timestamp").unique().sort("timestamp").with_row_index("i")
rows_behind = (
    report["missing_classified"]
    .filter(pl.col("where") != "leading")
    .join(sessions, on="timestamp")
    .join(
        features.select("symbol", "timestamp").join(sessions, on="timestamp"),
        on="symbol",
        suffix="_b",
    )
    .filter(pl.col("i_b").is_between(pl.col("i") - LEADING_BUDGET, pl.col("i") - 1))
    .group_by(["symbol", "i"])
    .len()
)
outside = (
    report["missing_classified"].filter(pl.col("where") != "leading").join(sessions, on="timestamp")
)
if outside.height:
    starved = outside.join(
        rows_behind.filter(pl.col("len") >= LEADING_BUDGET), on=["symbol", "i"], how="anti"
    )
    print(
        f"of {outside.height:,} missing keys outside the warmup, {starved.height:,} "
        f"({starved.height / outside.height:.2%}) have fewer than the {LEADING_BUDGET} rows the "
        "null policy reads behind them"
    )

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 签核
#
# **标签声明键的覆盖率为 98.10%，缺失模式恰好是一个窗口在两个位置出现。** 6,704 个缺失键中有 6,560 个位于标的首个特征行之前；每个标的缺失时段数的中位数为 6，对照预算 21；其中只有一个标的超过预算，超出部分为 18 个键。其余 138 个缺失位于 10 只标的自身区段内，缺失窗口的**最长值恰为 21 个交易时段**——这是 null 策略在报价中断后重新预热造成的，因为窗口无法跨越缺口。检查确认了这一点，而非仅靠表格暗示：这些键中 97.83% 的键，其背后实际行数少于策略要求的 21 行。
#
# 内部缺失窗口的最长值恰好等于预算，这正说明该声明有其价值。若缺口长于窗口，就意味着原因不是重新预热；目前没有此类情况，因此后续运行若出现这种情况，就应视为需要调查的变化，而不能直接当作普通数值接受。
#
# **有 7,227 个键有特征行、但没有标签**；这是本案例研究中矩阵比标签*更宽*而非更窄的一个阶段。跨式组合收益要求在窗口两端为同一合约定价；特征只需要其之前的历史交易时段。因此，标签必须排除的某个决策日，特征矩阵仍可能描述。没有标签的特征行不会参与连接，因此保留而不删除。
#
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# - **按该量所在的网格计数窗口，而非按它碰巧占据的行。**
#   间歇性挂牌的工具会使 `shift(21)` 表示 21 次报价而非 21 个交易时段；这两者在本面板中近半数情况下并不相同。重新索引到标的交易时段，才能使登记表声明的回看长度名副其实。
# - **编写特征前先明确时序约定。**
#   登记表在配置中固定每个特征族的回看长度与滞后；预热断言、时序图和读者可运行的审查都读取这些数值，而不是从代码重新推导。
# - **当列名容易让人过度解读时，应说明该列的实际含义。**
#   每个交易日重新选择 30 日跨式组合后，其价格变化并不是任何人实际持有的收益；只有文字说明能补上这一点。
# - **通过重新构建检查留出期是否未被触碰，而不是只读代码。**
#   剔除较晚日期后重算面板并比较所有数值，可以发现任何跨样本拟合的变换，包括未被显式标记的变换。
# - **建模前先查看矩阵。**
#   分布、离散度、冗余和衰减分别会排除某种用法：没有横截面离散度就无法排名；若排序在持有期内已衰减，就不能按这一频率交易。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 溢价将前瞻报价与滞后估计进行对比。它只有在已实现波动率于合约存续期间持续时才构成溢价；本 notebook 采用这一假设，但不检验它。
# - 最小观测数规则以可比性换取覆盖率：基于 202 个报价构建的 252 时段 z-score，与基于 252 个报价构建的并非同一统计量；下游也无法知道实际使用的是哪一种。
# - 每个股票—交易时段只物化一份 30 日平值跨式组合，因此这里完全无法观察期限结构和曲面两翼。偏度列只是单一执行价下两条腿之间的残差，并非波动率微笑。
# - 此处每个特征都是预先写定的规则。`04_model_based_features` 会增加由模型输出构成的特征；这些规则由数据估计。
