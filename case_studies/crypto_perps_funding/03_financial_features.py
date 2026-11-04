# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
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
# <a id="crypto-perps-funding-feature-engineering"></a>
#
# # 加密货币永续合约资金费率：特征工程
#
# 永续期货没有到期日，因此将其价格与现货联系起来的唯一机制，是持仓双方之间的资金支付。这笔支付就是资金费率，费率正负决定付款方向：费率为正时，多头持仓者向空头持仓者付款；费率为负时则反过来。费率符号主要由合约价格偏离现货的幅度决定，但并非完全如此——交易所还会加入一个较小的利息项，因此即使合约价格略低于现货，多头仍可能需要支付。通常每八小时结算一次，但交易所可以缩短个别合约的结算间隔；第 B 节会统计这种情况在本样本中出现的频率。
#
# 交易所根据**溢价指数**计算资金费率；该指数是交易所发布的指标，用于衡量合约价格相对所跟踪现货价格的偏离程度。有两个概念都带有这个名称，而本 notebook 只使用其中一个：资金费率公式对截至结算时点的整个区间内溢价指数进行时间加权平均，再加入利息项和上限；下方特征使用的则是 `premium_index_close`，即每根八小时 bar 收盘时的指数值。用于比较不同合约的每个特征，都是对该序列和已结算费率的变换；另有少数特征描述形成排序时的条件，数据来自其他来源——用合约自身价格计算波动率、用时间戳判断每行属于一天中的哪次结算，以及用配置确定手续费档位。每个特征首先必须回答的不是它能否预测，而是它在当时是否可知：结算时点上哪些观测已经发布，特征又如何利用这些观测？
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在编写特征计算代码之前，先明确它的时间约定——回看窗口和信息滞后
# - 将数据提供方的 bar 时间戳从开盘时点改为数据可知时点，并理解后续的移位、连接和窗口为何都依赖这一决定
# - 验证屏蔽较晚的结算数据后，每个特征值仍保持不变，以此区分滚动历史统计量与在整个样本上拟合的统计量
# - 在模型使用特征集之前，检查其尺度、离散程度、冗余性和衰减情况
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中参考、前置条件与产物
#
# 第 8 章。通过 `load_crypto_perps()` 读取每八小时的永续合约 bar 和溢价指数，通过 `load_funding_rates()` 读取 Binance 官方结算序列，并读取 `config/setup.yaml`。写入 `features/financial.parquet` 及其 `.digest.json` 旁文件。该文件由 [`04_model_based_features`](04_model_based_features.ipynb) 逐折拟合状态和波动率特征时使用，也由 [`05_evaluation`](05_evaluation.ipynb) 用于检验这些特征是否具有预测能力。 [`02_labels`](02_labels.ipynb) 以与第 B 节相同的方式标记前向收益，因此时间戳相同的特征行和标签行描述同一项决策；本 notebook 不读取标签。

# %%
"""加密永续合约资金费率：特征工程。"""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import yaml
from IPython.display import display
from ml4t.engineer.features.ml import percentile_rank_features

from case_studies.crypto_perps_funding.funding_data import load_funding_rates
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
    contiguous_run,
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
    rolling_zscore,
    trailing_volatility,
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_crypto_perps
from utils.paths import get_case_study_dir

apply_notebook_warning_policy()

CASE_DIR = get_case_study_dir("crypto_perps_funding")
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# `START_DATE` 未设置，因此下方加载器会返回每个永续合约的完整历史。读者可以通过 Papermill 覆盖该值，使 notebook 在较短窗口上运行。这里没有对应的 symbol 数量上限：结算时点内的特征会将每个永续合约与同一时点交易的其他合约比较，截断投资范围会改变这些特征的所有取值。

# %% tags=["parameters"]
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 所有窗口、截尾边界、手续费档位、排序列和留出边界都声明在 `config/setup.yaml` 中，并在此绑定。若在单元中手工填写窗口数值，就会产生一份副本；预热期审计和时间示意图都必须与之保持一致，任一处首次修改时两者就可能发生偏离。每个窗口映射使用 `suffix: bars`：部分特征系列输出的名称带小时单位，其他系列带天数单位；后续各阶段都将这些名称视为 schema 来读取。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
features_cfg = setup["features"]
FAMILIES = families_from_config(setup)
W = features_cfg["windows"]
CLIP = features_cfg["clip"]
MAJORS = set(features_cfg["majors"])
RANKED = features_cfg["ranked"]
REDUNDANCY_CUT = features_cfg["redundancy_cut"]
BAR_HOURS = features_cfg["bar_hours"]
BARS_PER_YEAR = setup["evaluation"]["periods_per_year"] * 24 / BAR_HOURS
HOLDOUT_START = datetime.fromisoformat(setup["evaluation"]["holdout_start"]).replace(tzinfo=UTC)
WINDOW_END = datetime.fromisoformat(setup["evaluation"]["holdout_end"]).replace(
    tzinfo=UTC
) + timedelta(days=1)

print(f"{len(FAMILIES)} declared families, {BAR_HOURS}-hour settlement bars")
print(f"Holdout opens {HOLDOUT_START.date()}; Section D rebuilds the panel without it")

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 研究假设认为哪些信息有用
#
# 研究假设关注横截面上的拥挤程度。当永续合约价格高于现货指数时，多头向空头支付费用以维持合约仓位；这笔费用的大小反映了持仓有多偏向一侧。预期资金费率支付最高的永续合约，在之后的结算周期中会相对于投资范围中的其他合约走弱。由此得到三点。
#
# **信号特征系列**包括资金费率及其计算所依据的溢价，并以四种形式表示，而非只使用一种，因为原始溢价既不能跨 symbol 比较，也不能跨市场状态比较。这四种形式是：原始水平、相对于自身历史的 z-score、结算时点内的百分位，以及溢价回归的速度。`05_evaluation` 会检验效应体现在哪种表示中。
#
# **条件变量**描述市场状态。平静的一周与连环强平期间的拥挤解除方式不同；连环强平是指价格下跌迫使杠杆仓位平仓，进一步压低价格并引发更多平仓。因此，特征矩阵还包含溢价和价格的离散程度、短期相对于长期的波动率比值、持续溢价指标以及结算时段。这些特征之间不做排序；它们说明形成排序时所处的环境，这一信息由登记表的 `role` 列记录，无法从特征数值中通过断言恢复。
#
# **失效模式**与特征系列一并说明，而非事后才发现：交易所将资金费率限制在固定边界内，因此在最重要的市场状态下，费率可能不再变化；动量和均值回归则以相反符号读取同一序列，因此模型同时使用二者时可能发现它们相互抵消。登记表中的所有滞后均为零；第 B 节将证明这一设置成立。

# %%
register_frame(FAMILIES).select(["family", "role", "inputs", "lookback (bars)", "lag (bars)"])

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入及其可观测时点
#
# Binance 使用每根 kline 的 bar **开盘**时间标记数据，因此时间戳为午夜的行记录的是八小时后才会知道的收盘价、成交量和溢价指数。在进行任何连接、移位或筛选之前，先将时间序列向前移动一个 bar 的长度；转换后的 `timestamp` 就是完整 bar 可用的边界。
# [`02_labels`](02_labels.ipynb) 也采用相同转换，因此时间戳相同的特征行和标签行描述同一项决策。
#
# 官方结算序列无需做这样的移位。它的 `calc_time` 本身就是结算时点；费率由截至该时点的区间溢价时间加权平均值、利息项和交易所上下限共同决定，因此在某个时间戳上的 `funding_rate`，其最新输入也截至该时间戳。下方最后两行用于检验这一点：若费率由截至自身时间戳的区间决定，它应能跟踪该区间的收益；若费率时间戳提前一个 bar，就会转而跟踪下一个区间的收益。
#
# 一个特征在资金费率序列自身的时钟上求和，而不是在八小时面板上固定取若干行。当溢价明显偏离其区间时，Binance 会将某个合约的结算间隔缩短到两小时或四小时；在这种时期内，七天内会有超过 21 次结算。因此，固定求和 21 行会遗漏实际现金流；改为在七天的*时间窗口*内求总和，并纳入其中所有结算。下方打印的缩短间隔次数显示这种情况影响了多少样本。
#
# **第 C 节的每个 symbol 窗口都按结算次数计数，但面板并非每次结算都有一行。**2022 年有两个时段交易所未发布部分合约的 bar，分别持续两天和三天，因此相邻数据行之间有时相隔数天。若直接在永续合约行上移位或滚动，就会把跨越中断的变动当作一次结算收益，也会把跨越中断的窗口误当成覆盖了标称长度。`_run` 为每个永续合约的连续结算区间编号；下方所有窗口都按 `SERIES = ["symbol", "_run"]` 分组计算：跨过缺口时不返回数值，并在缺口后重新预热。下方打印的计数表示这些缺口将面板分成了多少个连续区间。

# %%
available_at = (pl.col("timestamp") + pl.duration(hours=BAR_HOURS)).alias("timestamp")
prices = (
    load_crypto_perps(frequency=f"{BAR_HOURS}h", start_date=START_DATE)
    .with_columns(available_at)
    .filter(pl.col("timestamp") < WINDOW_END)
    .sort(["symbol", "timestamp"])
)
funding = load_funding_rates(symbols=prices["symbol"].unique().to_list())
required = {"open", "high", "low", "close", "volume", "premium_index_close"}
assert not required - set(prices.columns), (
    f"loader missing {sorted(required - set(prices.columns))}"
)

cashflow_label, cashflow_days = next(iter(W["funding_cashflow"].items()))
cashflows = (
    funding.with_columns(pl.col("funding_rate").clip(lower_bound=0.0).alias("_paid"))
    .rolling(
        index_column="timestamp", period=f"{cashflow_days}d", group_by="symbol", closed="right"
    )
    .agg(pl.col("_paid").sum().alias(f"cum_positive_funding_{cashflow_label}"))
)
panel = (
    prices.join(
        funding.select("timestamp", "symbol", "funding_rate"),
        on=["timestamp", "symbol"],
        how="left",
    )
    .join(cashflows, on=["timestamp", "symbol"], how="left")
    .with_columns(
        contiguous_run("timestamp", "symbol", size=timedelta(hours=BAR_HOURS)).alias("_run")
    )
)
SERIES = ["symbol", "_run"]
observability = panel.sort(["symbol", "timestamp"]).select(
    pl.corr(pl.col("funding_rate"), pl.col("close").log().diff().over(SERIES)).alias("backward"),
    pl.corr(
        pl.col("funding_rate"), pl.col("close").log().diff().over(SERIES).shift(-1).over(SERIES)
    ).alias("forward"),
)
print(f"{len(panel):,} settlement bars over {panel['symbol'].n_unique()} perpetuals")
print(f"{panel['funding_rate'].is_not_null().mean():.4%} of them carry an official settlement")
print(f"{funding.filter(pl.col('funding_interval_hours') != BAR_HOURS).height} shortened intervals")
print(
    f"{panel.select(SERIES).n_unique() - panel['symbol'].n_unique()} gaps in the "
    f"{BAR_HOURS}-hour bars split a perpetual's history"
)
print(f"funding against the interval it is computed from: {observability['backward'][0]:+.4f}")
print(f"funding against the interval that follows it:     {observability['forward'][0]:+.4f}")

# %% [markdown]
# <a id="what-is-actually-in-the-panel"></a>
#
# ### 面板中实际包含什么
#
# 投资范围是固定的 19 个永续合约清单，并且面板不平衡：合约在 Binance 上市后才会进入面板，上市前不会回填数据。下表列出本 notebook 后续各节依赖的三项属性；完整的投资范围说明见 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb)。
#
# **首次结算**是某个合约首次贡献 bar 的时点；上市日期的差异使面板不平衡，因此 C.5 按当前报价合约数而非固定的 19 个合约归一化其横截面位置。**缺失溢价**统计交易所未发布溢价指数的 bar 数；第 E 节测量的正是这些缺口造成的影响，而且缺口在各合约间分布不均。**手续费档位**对应 `cost_tier_alt` 特征，记录的是假设而非测量值：配置假设规模最大的五个合约可按 2 个基点的 maker 费率被动成交，其余合约则需以 4 个基点主动获取流动性。该特征进入矩阵后，只供模型作为条件变量使用；它不会设定下游实际交易成本——回测配置对所有合约收取相同的佣金率——因此结果中两组之间的差异来自模型使用该列，而非两组被收取了不同费用。

# %%
universe = (
    panel.group_by("symbol")
    .agg(
        pl.col("timestamp").min().dt.date().alias("first settlement"),
        pl.len().alias("bars"),
        pl.col("premium_index_close").is_null().sum().alias("missing premium"),
    )
    .with_columns(
        pl.when(pl.col("symbol").is_in(list(MAJORS)))
        .then(pl.lit("maker"))
        .otherwise(pl.lit("taker"))
        .alias("fee tier")
    )
    .sort(["first settlement", "symbol"])
)
with pl.Config(tbl_rows=universe.height, tbl_cols=universe.width):
    display(universe)

# %% [markdown]
# <a id="c-feature-construction-one-subsection-per-family"></a>
#
# ## C. 特征构建（每个特征系列单独成节）
#
# <a id="c1-carry-the-funding-rate-and-the-premium-it-is-computed-from"></a>
#
# ### C.1 套息：资金费率及其计算依据的溢价
#
# z-score 是各特征系列共享的滚动计算基础：使用每行自身历史数据计算均值和离散程度，并除以离散程度。案例研究辅助函数用 `EPS` 将分母下限限制在零以上，使从未变化的序列窗口返回有界数值，而非除以零。但它无法弥补没有可计算离散程度的窗口——仍在预热期的窗口或跨越缺失观测的窗口，在应用下限前就是空值，应用后仍为空值。截尾不是防护机制，而是配置中声明的一项选择，因为结算日的异常值可能决定模型读取的尺度。
#
# 半衰期在此本地计算，因为没有库调用涵盖这一指标。它表示结算费率的偏离减半所需时间，并由滚动 AR(1) 系数推得。该系数是用费率对其自身前一期取值回归所得的斜率：
# $\rho = \mathrm{Cov}(r_t, r_{t-1}) / \mathrm{Var}(r_{t-1})$。这是斜率而非相关系数；相关系数还会除以两者的标准差。若序列以 $\rho$ 的速度按几何级数衰减，则半衰期为 $-\log 2 / \log|\rho|$ 个周期。两个矩均在历史回看窗口内计算，不会跨整个样本估计；当系数接近 1、推导出的半衰期趋于无穷时，会对结果截尾。
#
# 其中有两项选择值得明确说明，因为读者在自己的数据上构建相同特征时也会遇到。第一，分母通过检查是否**大于零**来防护，而非下限截到 `EPS`。只有当下限远低于所保护的数值时，截底才是防护；这取决于单位，而非代码。此处分母是费率的方差，而费率的典型量级为一个基点；平方后，整个分布都落在下限附近。下方的测量会显示该下限在分布中的位置。如果下限落入分布主体，截底就不再是防护，而开始决定结果；此时正确的防护应当是检查正值。
#
# 第二，无法估计的系数没有一个通用且合理的默认值，因此应分别命名处理情形，而不是都归入一个 `otherwise`。滚动矩尚未生成前，没有系数，列值为空。系数恰为零表示序列**已经**回归，因此半衰期应为配置下限；另一种看似合理的做法是为这些行赋予窗口长度，却会把持续性最低的行报告成衰减最慢。

# %%
def carry_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算资金费率和溢价水平、经离散程度归一化的值，以及回归速度。"""
    z = CLIP["zscore"]
    df = df.with_columns(
        [
            rolling_zscore("premium_index_close", bars, SERIES)
            .clip(-z, z)
            .alias(f"premium_zscore_{label}")
            for label, bars in W["premium_zscore"].items()
        ]
        + [
            rolling_zscore("funding_rate", bars, SERIES)
            .clip(-z, z)
            .alias(f"funding_rate_zscore_{label}")
            for label, bars in W["funding_zscore"].items()
        ]
        + [pl.col("premium_index_close").alias("premium_level")]
    )
    for label, bars in W["funding_half_life"].items():
        df = funding_moments(df, bars).with_columns(
            half_life(bars, clip_variance=False, zero_to_window=False).alias(
                f"funding_half_life_{label}"
            )
        )
    return df.drop("_cov", "_var")


def funding_moments(df: pl.DataFrame, bars: int) -> pl.DataFrame:
    """计算结算序列与其自身滞后值之间的滚动协方差，以及该滞后值的滚动方差。"""
    lagged = pl.col("funding_rate").shift(1).over(SERIES)
    return df.with_columns(
        (
            (pl.col("funding_rate") * lagged).rolling_mean(bars).over(SERIES)
            - pl.col("funding_rate").rolling_mean(bars).over(SERIES)
            * lagged.rolling_mean(bars).over(SERIES)
        ).alias("_cov"),
        lagged.rolling_var(bars, ddof=0).over(SERIES).alias("_var"),
    )


def half_life(bars: int, *, clip_variance: bool, zero_to_window: bool) -> pl.Expr:
    """根据滚动估计的 AR(1) 系数推导半衰期，并提供两个可切换的错误实现。

    这些标记并非复现某次历史修订，而是各自重现一种可能的估计错误，因此下方单元可以针对每种错误实现作断言，而不必依赖与修复代码并列存放的固定样例。
    """
    floor, ceiling = CLIP["half_life"]
    if clip_variance:
        # 对分母截底，而非检查正值：截尾代替了正值检验，因此非正方差仍会参与除法并产生数值，而非空值。
        rho = (pl.col("_cov") / pl.col("_var").clip(lower_bound=EPS)).clip(
            -CLIP["ar1"], CLIP["ar1"]
        )
    else:
        rho = (
            pl.when(pl.col("_var") > 0)
            .then(pl.col("_cov") / pl.col("_var"))
            .clip(-CLIP["ar1"], CLIP["ar1"])
        )
    if zero_to_window:
        # 将接近零的系数映射到窗口长度，并使用这类分支常见的内层对数截尾。
        return (
            pl.when(rho.is_null())
            .then(None)
            .when(rho.abs() > 1 / bars)
            .then(-np.log(2) / rho.abs().log().clip(lower_bound=-10))
            .otherwise(pl.lit(float(bars)))
            .clip(floor, ceiling)
        )
    return (
        pl.when(rho.is_null())
        .then(None)
        .when(rho == 0)
        .then(pl.lit(floor))
        .otherwise(-np.log(2) / rho.abs().log())
        .clip(floor, ceiling)
    )


# %% [markdown]
# `EPS` 能否作为分母下限，取决于此面板采用的单位；直接检查比推测更省事。将滚动方差直接与下限比较：如果下限落在分布主体内，而非远低于分布，那么被截底的分母会在这些行返回下限，报告出的半衰期也就由这个常数决定，而非由费率决定。对任何要复用共享 epsilon 的序列，都值得先做同样比较：同一个数值分别用百分比和基点表示时，平方后会相差四个数量级，因此只有一种单位尺度能高于固定下限。

# %%
_bars = W["funding_half_life"]["14d"]
_var = funding_moments(panel.sort(["symbol", "timestamp"]), _bars)["_var"]
_estimable = _var.drop_nulls()
print(f"denominator floor EPS:                        {EPS:.0e}")
print(f"median trailing variance of the settled rate: {_estimable.median():.2e}")
print(f"share of estimable rows below that floor:     {(_estimable < EPS).mean():.2%}")
print(f"share the positivity test rejects instead:    {(_estimable <= 0).mean():.2%}")


# %% [markdown]
# notebook 中没有其他检查能固定这两个实现分支。即使再次对分母截底，或将近零系数映射到窗口长度，预热期审计和封存检查也都会通过，因此它们都无法发现估计器被悄然改变。由于表达式写在本单元中，单独的测试文件只能重新实现该表达式，最终也只会与其旁边的代码保持一致。
#
# 因此，两种错误实现仍可通过估计器标记启用；notebook 输出的列会在整个面板上分别与它们作断言比较。凡是统计量定义在使用它的 notebook 内部，都值得借鉴这种方式：通过开关重现错误，比固定样例更省事；数据变化时它仍然有效。两种替代实现分别检查，因为同时检查二者的断言无法说明究竟捕获了哪一种。

# %%
_sorted = panel.sort(["symbol", "timestamp"])
# `now` 从 `carry_features` 的输出中读取，而非在此重新计算。若在此处显式填写各标记后再计算，就会让本单元与自身保持一致；无论 `carry_features` 如何被修改，检查都可能通过。
_v = funding_moments(_sorted, _bars).select(
    carry_features(_sorted)["funding_half_life_14d"].alias("now"),
    half_life(_bars, clip_variance=True, zero_to_window=False).alias("eps_clipped"),
    half_life(_bars, clip_variance=True, zero_to_window=True).alias("both_defects"),
    ((pl.col("_var") > 0) & (pl.col("_var") < EPS)).alias("thin"),
)
_thin = _v.filter(pl.col("thin"))
_differs = (_thin["now"] - _thin["eps_clipped"]).abs() > 1e-9
# 预热期行没有可供回归的系数，因此不可能通过该分支取到窗口长度。比例只在存在系数的行中计算，否则仅预热期行就会满足检查。
_estimated = _v.filter(pl.col("both_defects").is_not_null())
_at_window = (_estimated["both_defects"] == float(_bars)).mean()
assert (_v["now"] == float(_bars)).sum() == 0, "a reverted coefficient reports the window length"
assert _differs.mean() > 0.5, "the variance is being clipped: thin rows agree with the EPS oracle"
assert _at_window > 0.01, "no row reaches the window length carrying both defects"
print(f"variance positive but below the shared floor on {_v['thin'].mean():.2%} of rows")
print(f"  of those, {_differs.mean():.2%} would move if the denominator were floored there")
print(f"at the window length, of rows with a coefficient: {_at_window:.2%} with both, 0 now")


# %% [markdown]
# <a id="c2-mean-reversion-where-the-premium-sits-in-its-own-recent-range"></a>
#
# ### C.2 均值回归：溢价在自身近期区间中的位置
#
# 滚动百分位由 `ml4t.engineer.features.ml.percentile_rank_features` 计算；它将当前溢价与截至当前时点的窗口进行比较。这是*时间序列*百分位，而非横截面百分位：它回答“该 symbol 近期是否偏高”，第 C.5 节回答的则是“相对于其他合约当前支付水平是否偏高”。当整个投资范围同步变动时，两者会给出不同结果，因此作为两个独立特征保留。


# %%
def mean_reversion_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算相对滚动均值的偏差、在历史窗口分布中的位置，以及符号持续性。"""
    windows = W["premium_quantile"]
    ranks = percentile_rank_features(RANKED, windows=list(windows.values()))
    return df.with_columns(
        [
            (pl.col(RANKED) - pl.col(RANKED).rolling_mean(bars).over(SERIES)).alias(
                f"premium_dev_mean_{label}"
            )
            for label, bars in W["premium_dev_mean"].items()
        ]
        + [
            ranks[f"rank_{bars}"].over(SERIES).alias(f"premium_quantile_pos_{label}")
            for label, bars in windows.items()
        ]
        + [
            (pl.col(RANKED) > 0)
            .cast(pl.Float64)
            .rolling_mean(bars)
            .over(SERIES)
            .alias(f"premium_persistence_{label}")
            for label, bars in W["premium_persistence"].items()
        ]
    )


# %% [markdown]
# <a id="c3-momentum-how-the-premium-got-where-it-is"></a>
#
# ### C.3 动量：溢价如何到达当前水平
#
# 计算六种历史窗口差值，以及两种差值之间的差异。加速度特征比较短窗口与长窗口，因此，若溢价在上次结算时扩大、但整周都在收窄，其读数会不同于短期和较长期趋势同时扩大的情形。

# %%
def momentum_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算六个预测期上的溢价差、资金费率变化以及两个加速度特征。"""
    horizons = W["premium_momentum"]
    df = df.with_columns(
        [
            (pl.col(RANKED) - pl.col(RANKED).shift(bars).over(SERIES)).alias(
                f"premium_change_{label}"
            )
            for label, bars in horizons.items()
        ]
        + [
            (pl.col("funding_rate") - pl.col("funding_rate").shift(bars).over(SERIES)).alias(
                f"funding_rate_change_{label}"
            )
            for label, bars in W["funding_change"].items()
        ]
    )
    short, medium, long = list(horizons)[1:4]
    return df.with_columns(
        (pl.col(f"premium_change_{short}") - pl.col(f"premium_change_{medium}")).alias(
            "premium_accel_short"
        ),
        (pl.col(f"premium_change_{medium}") - pl.col(f"premium_change_{long}")).alias(
            "premium_accel_medium"
        ),
    )


# %% [markdown]
# <a id="c4-volatility-two-dispersions-that-are-not-the-same-quantity"></a>
#
# ### C.4 波动率：两种不同的离散程度
#
# 价格波动率是根据永续合约对数收益计算的共享滚动基础特征，并按本案例研究自己的 bar 数年化，使其处于常用的波动率尺度上，并能与另外八个案例研究比较。溢价波动率则保持原单位，不做年化：溢价指数是以自身单位表示的费率，而非收益；乘以时间平方根因子会得到一个含义不同于年化波动率的数值。

# %%
def volatility_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算溢价和价格在历史窗口内的离散程度，以及短期相对于长期的比值。"""
    df = df.with_columns(
        [
            pl.col("_premium_change").rolling_std(bars).over(SERIES).alias(f"premium_vol_{label}")
            for label, bars in W["premium_volatility"].items()
        ]
        + [
            trailing_volatility("_log_return", bars, SERIES, periods_per_year=BARS_PER_YEAR).alias(
                f"price_vol_{label}"
            )
            for label, bars in W["price_volatility"].items()
        ]
    )
    short, medium, long, longest = list(W["premium_volatility"])
    cap = CLIP["vol_ratio"]
    return df.with_columns(
        (pl.col(f"premium_vol_{short}") / pl.col(f"premium_vol_{long}").clip(lower_bound=EPS))
        .clip(upper_bound=cap)
        .alias("vol_ratio_short"),
        (pl.col(f"premium_vol_{medium}") / pl.col(f"premium_vol_{longest}").clip(lower_bound=EPS))
        .clip(upper_bound=cap)
        .alias("vol_ratio_medium"),
    )


# %% [markdown]
# <a id="c5-cross-sectional-position-within-one-settlement"></a>
#
# ### C.5 单次结算内的横截面位置
#
# 三项统计都通过 `.over("timestamp")` 计算，因此每项都读取该结算时点正在交易的所有 symbol，不读取其他日期。百分位使用共享基础函数，其分母为计数加 1：这样溢价最高的永续合约不会落在边界处，结果表示它在横截面中的位置，而非将排名除以自身最大值。这个区别使结果可以跨日期比较；上表说明此处为何重要——面板不平衡，早期结算时点只有少数合约参与排序，后期则有 19 个。若排名除以自身最大值，不论它胜过的是 2 个合约还是 18 个，溢价最高者都会位于同一量表的顶端。


# %%
def cross_sectional_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算相对结算中位数的偏差、z-score，以及已支付资金费率的离散程度。"""
    return df.with_columns(
        (pl.col(RANKED) - pl.col(RANKED).median().over("timestamp")).alias("premium_vs_median"),
        (
            (pl.col(RANKED) - pl.col(RANKED).mean().over("timestamp"))
            / pl.col(RANKED).std().over("timestamp").clip(lower_bound=EPS)
        )
        .clip(-CLIP["zscore"], CLIP["zscore"])
        .alias("premium_xs_zscore"),
        pl.col("funding_rate").std().over("timestamp").alias("xs_funding_dispersion"),
    )


# %% [markdown]
# <a id="c6-regime-and-calendar"></a>
#
# ### C.6 市场状态与日历
#
# 振荡指标是相对强弱指数（RSI）：将近期上涨幅度占比映射到 0–100 的范围。因此，若溢价近期持续扩大，读数会接近 100；若持续收窄，读数则接近 0。标准形式为库函数 `ml4t.engineer.features.momentum.rsi`，此处有意不使用它。该函数采用 Wilder 平滑，即递归平均，每个值都由前一个值计算得到；递归计算无法跳过缺失观测。溢价指数存在缺口，合约遇到的第一个缺口会传播到之后的所有值。固定窗口平均在两种情况下都有明确定义：窗口跨越缺口时返回空值，缺口离开窗口后则恢复为可用数值。这是两种不同的统计量，而非同一统计量的两种实现，因此该列不称为 Wilder RSI。
#
# 结算时段和手续费档位是仅有的两个不需要回看的列：时段由时间戳决定，档位则来自配置中声明的固定清单。


# %%
def regime_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算持续溢价指标、有界振荡指标、结算时段和手续费档位。"""
    return df.with_columns(
        [
            pl.when(pl.col(RANKED) > 0)
            .then(1.0)
            .otherwise(-1.0)
            .rolling_mean(bars)
            .over(SERIES)
            .alias(f"premium_regime_{label}")
            for label, bars in W["premium_regime"].items()
        ]
        + [
            (
                100
                - 100
                / (
                    1
                    + pl.col("_premium_change").clip(lower_bound=0).rolling_mean(bars).over(SERIES)
                    / (-pl.col("_premium_change"))
                    .clip(lower_bound=0)
                    .rolling_mean(bars)
                    .over(SERIES)
                    .clip(lower_bound=EPS)
                )
            ).alias(f"premium_rsi_{label}")
            for label, bars in W["premium_rsi"].items()
        ]
        + [
            (pl.col("timestamp").dt.hour() // BAR_HOURS).cast(pl.Int32).alias("funding_session"),
            pl.when(pl.col("symbol").is_in(list(MAJORS)))
            .then(0)
            .otherwise(1)
            .cast(pl.Int32)
            .alias("cost_tier_alt"),
        ]
    )


# %% [markdown]
# <a id="c7-the-order-the-three-steps-run-in"></a>
#
# ### C.7 三个步骤的执行顺序
#
# 上述特征都由单个永续合约自身历史计算，因此这些步骤的先后顺序无关紧要。四项结算时点内的统计则不同：空值处理策略必须放在**两组步骤之间**，而不是全部步骤之后。百分位、中位数和离散程度都是相应横截面的属性，因此不会进入特征矩阵的永续合约，也不能参与横截面计算；否则会改变其他每个永续合约的结果。应先筛选，再仅使用筛选后保留的行计算横截面统计。
#
# 该顺序决定了使用哪个横截面，但还不能保证横截面有效。z-score 和离散程度都使用结算时点上的标准差，而单个观测无法定义标准差；因此，若筛选后该时点只剩一个永续合约，这两项都无法计算。筛选还需满足第二个条件：只有至少 `MIN_CROSS_SECTION` 个永续合约通过筛选，结算时点才会进入矩阵；中位数和百分位也遵循这一条件，因为只有一个成员的横截面根本不存在相对位置。


# %%
def per_symbol_features(df: pl.DataFrame) -> pl.DataFrame:
    """在任何筛选之前，仅根据单个永续合约自身历史计算的全部特征。"""
    return (
        df.sort(["symbol", "timestamp"])
        .with_columns(
            (pl.col(RANKED) - pl.col(RANKED).shift(1).over(SERIES)).alias("_premium_change"),
            pl.col("close").log().diff().over(SERIES).alias("_log_return"),
        )
        .pipe(carry_features)
        .pipe(mean_reversion_features)
        .pipe(momentum_features)
        .pipe(volatility_features)
        .pipe(regime_features)
    )


# 最少需要两个观测，因为这是标准差有定义的最小横截面。该值不是调优选择，因此不会在配置中声明。
MIN_CROSS_SECTION = 2


def build_features(df: pl.DataFrame) -> pl.DataFrame:
    """将完整特征构建流程封装为一个函数，供第 D 节在较短面板上重新运行。"""
    trailing = per_symbol_features(df)
    eligible = trailing.drop_nulls(subset=[c for c in SYMBOL_COLS if c in trailing.columns])
    contested = eligible.filter(pl.len().over("timestamp") >= MIN_CROSS_SECTION)
    return contested.pipe(cross_sectional_features).with_columns(
        cross_sectional_percentile(RANKED, "timestamp").alias("premium_rank")
    )


# 资金费率和累计现金流两列在第 B 节连接后会作为特征输出，因此计算差集前须将其加回输入数据框的列集合；若直接取差集，这两列也会被删掉。
CARRIED = {"funding_rate", f"cum_positive_funding_{cashflow_label}"}
EXCLUDED = (set(panel.columns) | {"_premium_change", "_log_return"}) - CARRIED
XS_COLS = ["premium_vs_median", "premium_xs_zscore", "xs_funding_dispersion", "premium_rank"]

trailing = per_symbol_features(panel)
SYMBOL_COLS = sorted(c for c in trailing.columns if c not in EXCLUDED)
built = build_features(panel)
feature_cols = sorted(assign_families(SYMBOL_COLS + XS_COLS, FAMILIES))
print(f"{len(trailing):,} bars carrying {len(SYMBOL_COLS)} per-symbol features")
print(f"{len(built):,} pass the gate and carry the {len(XS_COLS)} within-settlement features")

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时间约定
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 各种计算读取什么
#
# 上方使用三类运算。**滚动**窗口以当前行为终点，向前读取固定数量的结算，并始终使用 `.over(SERIES)`，因此移位表示“该永续合约的上一次结算”，而非“文件中的上一行”；`SERIES` 中的连续区间编号保证即使 bar 有缺口，含义仍然成立。**横截面**统计——C.5 中的三项和百分位——使用 `.over("timestamp")`，因此读取该结算时点的所有永续合约，不读取其他日期。**基于时间的滚动**聚合则按照结算序列自身的时钟计算七日现金流，因此能覆盖交易所缩短结算间隔的时期。三类运算都不向未来读取；D.2 和 D.3 会通过验证来证明这一点，而非仅作断言。覆盖率图下方的 F4 会以图示呈现同一时间约定。
#
# <a id="d2-warmup"></a>
#
# ### D.2 预热期
#
# 历史回看窗口只有在积累了足够多的结算数据后才能生成数值，因此每个特征系列的开头都会有一段与回看长度相同的空值。审计会检查这段长度，而非仅作描述：若窗口尚未填满，某列就已有数值，说明它读取了不存在的 bar，这正是断言要捕捉的错误。即使窗口看起来很简单，也值得运行审计，因为它要捕捉的不是窗口长度错误，而是某个分支返回了默认值而非空值——若某列从样本第一根 bar 起就有数值，说明某处设置了默认值；一旦进入模型，默认值就与估计值无法区分。
#
# 审计在筛选前对面板运行，因为筛选会删除它要测量的预热期区段；审计按 `SERIES` 的每个连续区间运行，而非仅按永续合约运行，因此 bar 缺口后未重新开始的窗口也会被检出。

# %%
warmup_audit(
    trailing,
    {
        "premium_change_720h": W["premium_momentum"]["720h"],
        "premium_quantile_pos_30d": W["premium_quantile"]["30d"],
        "premium_zscore_14d": W["premium_zscore"]["14d"],
        "funding_rate_zscore_14d": W["funding_zscore"]["14d"],
        "funding_half_life_14d": W["funding_half_life"]["14d"],
        "price_vol_14d": W["price_volatility"]["14d"],
        "premium_vol_336h": W["premium_volatility"]["336h"],
        "vol_ratio_medium": W["premium_volatility"]["336h"],
        "premium_regime_72h": W["premium_regime"]["72h"],
    },
    entity=SERIES,
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 屏蔽留出期不会改变特征值
#
# 滚动历史统计和结算时点内统计有一项值得直接检验的共同性质：若只使用留出期之前的面板重新计算，在两个面板共有的行上应得到完全相同的数值。若参数是在整列上拟合的——例如 winsorize 截尾边界、缩放器或编码器——则不具备这一性质，因为截短整列会改变参数，进而改变应用该参数的每一行。将特征面板整体构建两次，可以一次检验完整流程和每个输出列，而非只抽查样本，也无需事先识别哪些变换使用了拟合参数。一侧为数值、另一侧为空值也会被计为差异；忽略空值的比较会掩盖这种失败。

# %%
seal = assert_values_agree(
    built.filter(pl.col("timestamp") < HOLDOUT_START),
    build_features(panel.filter(pl.col("timestamp") < HOLDOUT_START)),
    columns=feature_cols,
    keys=["timestamp", "symbol"],
)
seal.filter(pl.col("column").is_in(["premium_rank", "premium_xs_zscore", "funding_half_life_14d"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 矩阵组装与覆盖率
#
# 面板键为 `symbol` + `timestamp`。原始 open、high、low、close、volume 和溢价指数都不纳入矩阵：它们是特征的输入；若模型同时看到当期 close 和由同一价格推导的标签，就等于读取了答案。两个在小节之间传递的中间列也会排除。特意保留的例外是 `premium_level`，它以明确表示将作为信号输出的名称保留溢价指数。
#
# 空值策略只应用一次，位置就在 C.7：每行所有单 symbol 特征都已观测到，且该结算时点至少保留两个可用于横截面统计的永续合约，才会进入矩阵；之后横截面统计也只针对实际保留的行计算。删除整行是可用策略中最严格的一种，此处有意采用：若将空值交给模型，就必须另行告知模型如何处理；后续阶段包含无法处理空值的序列模型；另一种方案——向前填充或插补——则会凭空创造交易所从未发布的观测。下方断言会确认最终矩阵确实完整，而非仅依赖设计意图。
#
# 这样可以保证输出的每一行在所有特征列上都完整，但不能保证行与行连续：删除行会在结算序列中留下缺口。逐行读取该矩阵的模型——包括下游序列模型——会按行数构建窗口，因此跨越缺口的 60 行窗口，实际覆盖的结算周期会超过 60 个。输出面板具有这一性质，使用方必须读取时间戳列才能发现。
#
# 这种策略需要付出代价，在看覆盖率图之前值得先了解代价来自何处。永续合约 close 和成交量完整，另外两个输入则不完整：溢价指数存在零散缺口，少部分 bar 也没有官方结算数据，第 B 节会分别计数。任一输入缺一条观测，所有跨越该缺口的窗口都会变为空值。损失行数取决于统计量的形状：90 次结算的滚动窗口由连续 90 行构成，因此一个缺口会损失 90 行；而与 90 次结算之前的数值作差只读取两行，因此只损失两行。距离较近的缺口比相距较远的缺口损失行数少，因为失效区间会重叠——若两个缺口相隔 k 个结算周期且 k 小于窗口长度，损失的是窗口长度加 k 行，而非两倍窗口长度——但第二个缺口仍会增加额外损失。由于只有当一行的所有特征都有值时才会保留，矩阵中最长的窗口决定每个缺口的影响范围。
#
# 下方单元通过测量，而非根据哪些输入用于哪些特征进行推理，来区分因缺口和预热期而删除的行。每个合约的首个完整行作为分界：在此之前删除的行，是合约上市后仍在填充窗口；此后删除的行，说明该合约已能生成全部特征，但仍有输入缺失。第二张图因此是排除法归因，而非直接检查缺失输入——它不会指出具体缺的是两个输入中的哪一个，只能确认至少有一个缺失。按观测到的边界划分，而非重建原因，才能确保两部分之和恰好等于删除总数，没有遗漏。

# %%
features = built.select(["timestamp", "symbol", *feature_cols]).sort(["timestamp", "symbol"])
assert features.select(["timestamp", "symbol"]).is_duplicated().sum() == 0, "duplicate panel key"
incomplete = {c: features[c].null_count() for c in feature_cols if features[c].null_count()}
assert not incomplete, f"the gate left nulls behind: {incomplete}"
gaps = panel["premium_index_close"].is_null().sum()
first_complete = features.group_by("symbol").agg(pl.col("timestamp").min().alias("_first")).lazy()
discarded = (
    panel.lazy()
    .join(
        features.lazy().select("symbol", "timestamp").with_columns(pl.lit(True).alias("_kept")),
        on=["symbol", "timestamp"],
        how="left",
    )
    .filter(pl.col("_kept").is_null())
    .join(first_complete, on="symbol", how="left")
    .select((pl.col("timestamp") < pl.col("_first")).fill_null(True).alias("filling"))
    .collect()
)
filling_rows = int(discarded["filling"].sum())
print(f"{trailing.height:,} bars assembled, {features.height:,} complete on every feature")
print(f"{gaps:,} premium-index gaps in the input, {trailing.height - features.height:,} discarded")
print(f"  {filling_rows:,} of those are a contract still filling its windows after listing")
print(f"  {len(discarded) - filling_rows:,} are a missing input reaching through a window later")
assignment = assign_families(feature_cols, FAMILIES)
register_frame(FAMILIES, feature_cols).select(["family", "columns", "role", "representation"])

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 覆盖率随时间的变化
#
# 覆盖率图以筛选器所处理的面板为基础，而非以最终输出矩阵为基础。若在最终矩阵上绘图，只能确认筛选策略已执行——按构造所有特征的覆盖率都恰好为 1，没有其他信息。绘制筛选器读取的面板，才能显示样本中覆盖率在哪些位置损失。
#
# 覆盖率图本身不能说明原因，虚线边界也容易被过度解读。该线表示矩阵输出的最早一行——*最早上市*的合约完成窗口预热的那个结算时点——并不代表其他合约的预热状态。此面板不平衡，每个合约都从各自上市日期开始预热，因此几乎所有合约都要在该线右侧的某个时点才完成窗口填充；2022 年和 2023 年上市的合约则要晚数年。在任一合约仍处于预热期时，整个面板的非空行占比都会下降。2020 年的低谷来自合约逐步上市并填充窗口，上表给出了上市时间；2021 年之后更深的低谷则来自溢价指数缺口，这些缺口随机出现，且对最长窗口影响最大。上方计数区分了整个样本中的两类原因；图中则显示它们分别何时出现。
# 若缩短最长窗口，两类损失都会减少，因为较短窗口能更早预热、跨越的缺口也更少；但只有预热期损失完全由窗口长度决定——每个合约最多损失一段，其余缺口成本还取决于缺口数量。此处没有横截面特征系列，因为它尚未生成：C.7 会在筛选后，对保留的行计算这些特征。

# %%
plot_coverage_through_time(
    family_coverage(
        trailing, {c: f for c, f in assignment.items() if c in SYMBOL_COLS}, every="1mo"
    ),
    warmup_boundary=features["timestamp"].min(),
    title="Gaps in the premium index cost far more coverage than the warmup does",
    subtitle="Monthly non-null share per family before the null policy, on an axis scaled to the data",
    alt=(
        "Line chart of non-null share against date for the five per-symbol families - carry, mean "
        "reversion, momentum, volatility and regime - on a y-axis running from about 0.35 to one. "
        "Every family sits at one for most months, with sharp isolated dips scattered from 2020 "
        "to 2023 and a shallow one at the end of 2025. A dashed line at the left edge marks the "
        "first settlement at which the contracts listed at the start have filled their windows; "
        "the dips through the rest of 2020 are later contracts listing and filling theirs. The "
        "deepest dips come after that and are missing premium-index observations: mid-2021, where "
        "mean reversion falls to about 0.35 and volatility to about 0.6, then late 2022 and early "
        "2023. Mean reversion falls furthest at every dip because its longest window is the "
        "thirty-day percentile, and the other four follow it down by progressively less in the "
        "same months."
    ),
)

# %% [markdown]
# <a id="f4-the-timing-contract"></a>
#
# ### F4. 时间约定
#
# 图中绘出了登记表里的两个时间字段。每根条从决策时间戳向左延伸，长度表示该特征系列的回看范围。若某个特征系列需要等待数据——即它所依赖的最新输入在该决策之后才发布——条形末端和决策线之间就会出现缺口。本例中没有此类缺口，因为所有特征系列读取的观测都不晚于决策时间戳。这才是关键条件；它比要求共享同一网格更宽松：七日现金流会有意计入第 B 节所述的两小时和四小时缩短结算，这些结算时点位于八小时决策时点之间，但在决策时仍然可知。

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="settlement periods",
    title="Every family reads up to the settlement and none of them waits",
    subtitle="Register lookback per family; a gap at the right edge would be an information lag",
    alt=(
        "Horizontal bars, one per feature family, each extending leftward from the decision line "
        "by that family's lookback: ninety settlement periods for momentum and mean reversion, "
        "forty-three for carry and volatility, ten for regime and one for the cross-sectional "
        "family. Every bar reaches the decision line, and there is no hatched lag segment on any "
        "of them."
    ),
)

# %% [markdown] tags=["results"]
# 矩阵包含 **39 个特征**，共 **99,197 行**，覆盖 **19 个永续合约**，时间范围为 **2020-01-31** 至 **2025-12-31**，内容摘要为 **8e2640cd5107505f**。组装过程中，面板原有的 **108,298** 个结算 bar 中有 **9,101** 个被丢弃；其中大部分来自输入中缺失的 **537** 个溢价指数观测，而非预热期。

# %%
print(
    f"{len(feature_cols)} features, {len(features):,} rows, {features['symbol'].n_unique()} perps"
)
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}")

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征的表现
#
# 四项性质决定该矩阵是否可用：各特征的数值尺度、横截面是否有足够差异以便排序、同一排序被多少个不同名称重复表达，以及特征值能持续多久。这四项都是描述性指标，不读取标签。特征是否具有预测能力，需要结合交叉验证折评估，并在 `05_evaluation` 中检验。
#
# <a id="f2-feature-distributions"></a>
#
# ### F2. 特征分布
#
# 百分位面板呈现为梳齿状，而非通常的平坦块状，这反映了横截面本身的特征：19 个永续合约在每次结算时最多只能形成 19 个不同位置，且面板不平衡，因此可取值数量会随横截面宽度变化。该特征仍可跨日期比较，这正是它的设计目的；但对于期待连续输入的模型来说，它更接近有序类别变量。

# %%
plot_feature_distributions(
    features,
    [
        "funding_rate",
        "funding_rate_zscore_14d",
        "premium_level",
        "premium_zscore_14d",
        "premium_rank",
        "funding_half_life_14d",
    ],
    title="Normalizing spreads a spiked settled rate across a range a model can read",
    subtitle="The carry family, display tails clipped at the half-percent",
    alt=(
        "Six histograms in two rows. The raw funding rate and the premium level are both a narrow "
        "spike at zero with thin tails either side, and almost no usable spread. Their trailing "
        "z-scores are broad: the funding z-score peaks just above zero and trails off to the left "
        "to about minus four, the premium z-score is close to symmetric between minus three and "
        "three. The cross-sectional percentile is not smooth but a comb of isolated bars spread "
        "evenly across the range. The half-life is concentrated at the short end, with a tall bar "
        "at the lower clip and a body that thins out over the first few settlements."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 横截面离散程度随时间的变化
#
# 横截面策略要求合约之间存在差异。如果某次结算的区间收窄至零，就没有可供排序的对象，无论当日资金费率的平均水平如何。

# %%
plot_cross_sectional_dispersion(
    features,
    "funding_rate",
    every="1mo",
    title="The gap between the most and least crowded perpetual shuts in quiet markets",
    subtitle="Monthly mean of the per-settlement 10th-90th percentile band of the funding rate",
    alt=(
        "Shaded band of the 10th to 90th percentile of the realized funding rate per settlement, "
        "averaged by month, with the median drawn through it. The band is widest through 2020 and "
        "2021, peaking sharply in the first quarter of 2021, then narrows to close to nothing "
        "from 2022 onward with only a brief reopening in early 2024. The median tracks the band "
        "and sits a little above zero for almost the whole sample."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 冗余结构
#
# 两个特征即使由不同量构建，也可能高度同步，以致模型同时使用二者所得甚少。此处用于筛查这种情况。先在整个面板上对每个特征排序——合并所有合约和结算时点——再计算这些秩之间的相关性，因此在整个样本中同步升降的特征对，其距离 $1 - |\rho_s|$ 较小。取绝对值会使某个特征及其相反数归入同一组。图中的切分线位于配置所定义的冗余相关阈值处；右侧距离更小的合并，表示相关程度超过该阈值。
#
# 有两项局限需要记住，因为树状图容易让人对结果产生超出证据的信心。合并样本上的相关性，并不是多空策略实际使用的横截面排序：两个特征在整个样本中可能同步变化，但在某个结算时点仍会对投资范围给出不同排序。此外，达到切分阈值的相关性表示强关联，并不等于共线性——线性模型仍可估计两个系数，只是精度较低。因此，这只是用于探索哪些特征值得一起研究的筛查；是否从每组中选出一个代表特征，需要 `05_evaluation` 根据标签并结合交叉验证折来决定。

# %%
clusters = plot_redundancy_clusters(
    features,
    feature_cols,
    cut=REDUNDANCY_CUT,
    title="Adjacent horizons pair off; the premium and the settled rate stay apart",
    subtitle=r"Average linkage on $1 - |\rho_s|$, cut drawn at the redundancy threshold",
    alt=(
        "Dendrogram of all 39 features. The cut leaves 23 clusters, nine of which hold more than "
        "one feature. The largest is the normalized premium block, seven columns joined above the "
        "cut: both z-scores, all three percentile positions, and both deviations from a trailing "
        "mean. Two clusters hold three features each - the three premium volatility windows, and "
        "a cross-sectional group of the premium rank, the premium against the cross-sectional "
        "median, and the cross-sectional z-score. The other six are pairs: the realized funding "
        "rate with its seven-day cash flow; each oscillator with the premium change over its own "
        "window, once at one day and once at three; the regime indicator with premium "
        "persistence; the one-day premium volatility with the short volatility ratio; and the two "
        "price volatility windows. The remaining fourteen features stand alone and merge only "
        "near the root, among them the medium volatility ratio, the funding dispersion, the "
        "session marker and the premium level."
    ),
)

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排序稳定性
#
# 左图计算的是特征的自相关，而非任何收益的自相关，因此测量的是特征值能持续多久，而非它表现多好。每个永续合约都在恰好相隔一个滞后周期的结算对上单独估计，再对合约取中位数并给出自助法区间：若将所有 symbol-结算时点对合并计算相关性，只要不同 symbol 的水平不同，相关性就可能很高，无论任何一个 symbol 的值是否具有持续性。右图对排序而非数值水平提出相同问题，考察连续再平衡之间的关系；本例中的再平衡就是连续结算，因为这是案例研究采用的交易频率。
#
# 有两点值得从图中读出。滚动波动率和已结算费率在相邻结算之间大多保持排序；标准化溢价特征则很少保持排序。这只是在测量衰减：特征值及其排序变化有多快，整个分析没有使用标签。它是特征集能够提供的最早换手预警：如果排序到下次再平衡时已完全改变，每次查看时对应的持仓集合就会不同。但此处尚不能确定实际情况，因为策略交易行为还取决于排序如何映射为仓位、持有多少个标的、如何分配权重，以及配置在再平衡前规定的最低权重变化和最低交易规模。回测阶段会在这些规则下测量实际换手；本图说明哪些特征可能驱动换手。特征在当前预测期或更长预测期是否具有预测能力，要由 `05_evaluation` 根据标签检验，本图对此既不支持也不反驳。
#
# 第二点是：滞后阶数等于振荡指标自身窗口时，自相关会转为负值。当固定数量的差值本身没有记忆时，其有界平均会出现这种现象；这说明测量的是指标自身窗口，而非市场记忆。
#
# 右图需要再平衡时点列表，才能计算相邻时点之间的相关性。列表通过 Python 字典索引，时间精度为微秒；而该矩阵的时间戳精确到毫秒，因此传给绘图函数的副本会转换到匹配的精度。实际输出的矩阵仍保留原精度。

# %%
persistence_frame = features.with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
DECISION_DATES = persistence_frame["timestamp"].unique().sort().to_list()

plot_persistence(
    persistence_frame,
    ["funding_rate", "premium_zscore_14d", "premium_rank", "price_vol_14d", "premium_rsi_72h"],
    entity="symbol",
    max_lag=W["premium_zscore"]["14d"],
    decision_dates=DECISION_DATES,
    title="Volatility persists across rebalances; the normalized premium does not",
    subtitle="Median over perpetuals across two weeks of settlements; rank correlation across rebalances",
    alt=(
        "Two panels. On the left, autocorrelation against lag. The two-week price volatility "
        "starts at one and decays slowly to about 0.45 at the longest lag. The realized funding "
        "rate starts near 0.75 and falls to about 0.25. The premium z-score and the "
        "cross-sectional percentile both start near 0.25 and are at zero within about twenty "
        "settlements. The oscillator falls fastest, crossing zero and reaching about minus 0.35 "
        "at a lag equal to its own window before returning to zero. Bootstrap ribbons are narrow "
        "throughout. On the right, the rank correlation between consecutive rebalances orders "
        "them the same way: price volatility at one, the funding rate around 0.6, the percentile "
        "around 0.25, and the z-score and the oscillator both near 0.15."
    ),
)

# %% [markdown] tags=["results"]
# 综合四张图来看，矩阵的数值尺度可用，但存在较多重复特征，且排序变化很快。除最平静、几乎无可排序差异的时段外，横截面存在分歧；将样本中同步变化的特征归组后，**39** 列分成 **23** 组；只有滚动波动率和原始结算费率能在相邻结算时点间大致保持排序，标准化溢价特征的排序则几乎完全改变。这些都不代表预测能力，而本节图表也没有测量预测能力。

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 输出
#
# 矩阵写入 `features/financial.parquet`，下游流程都从此处读取。[`04_model_based_features`](04_model_based_features.ipynb) 会直接打开该文件，将其与主标签连接，并逐折拟合基于它构建的波动率和市场状态特征。[`05_evaluation`](05_evaluation.ipynb) 也会直接打开该文件，筛查每一列是否包含信息。`06_linear` 及之后的模型训练 notebook 则通过 `utils.modeling` 中的共享加载器读取；该加载器会将此文件、基于模型的特征和标签组装成一个训练数据框。
#
# parquet 旁边还会写入一个**伴随摘要文件**，即小型 JSON 文件，记录本次写入内容：数值本身的短哈希、行数、键列，以及构建该矩阵时各输入数据对应的哈希。哈希针对内容计算，而非文件字节，因此即使以不同的行顺序重写文件，哈希也不会改变；单个特征值变化则会使哈希改变。这是实验登记表无法独自完成的检查：登记表只记录特征集的*名称*，因此即使修正特征让所有下游数值发生变化，登记表中的记录也不会改变；伴随文件能让这种变化显现出来。

# %%
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=["symbol", "timestamp"],
    written_by="case_studies/crypto_perps_funding/03_financial_features.py",
    inputs={
        "load_crypto_perps": value_digest(prices),
        "load_funding_rates": value_digest(funding),
    },
)
print(f"Wrote case_studies/crypto_perps_funding/features/financial.parquet, {record['digest']}")
print(f"{len(set(clusters.values()))} redundancy clusters at the cut drawn in F5")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵包含什么，以及还需核验什么
#
# 对本阶段刚写入的文件有两个问题。第一个问题是各列的内容：空值有多少、恰为零的值占多少、极端值离主体分布有多远，以及是否有常量列。数值越过阈值后需要作出解释，但阈值本身不能决定结论：资金费率有三分之一的时段恰好为零，体现的是合约机制本身；动量特征若也出现同样情况，则属于缺陷。
#
# 第二个问题无法通过单纯统计空值来回答。**覆盖率应与标签声明的键集合比较，而不是与矩阵当前恰好包含的行比较。**某个 `(symbol, timestamp)` 有标签却没有特征行，就无法要求任何模型对它评分；在模型拟合之前，所有特征系列都会同时失去这个键。
#
# 覆盖不足本身不一定是缺陷，因此矩阵应先声明哪些行本就允许缺失；此处的缺失由两种机制共同决定。空值策略会在每个 symbol 的所有历史窗口特征都完成预热后保留该行，代价由登记表中最长的窗口决定，并按各永续合约自身的结算周期计数。**按 symbol 计算的窗口无法说明横截面筛选所造成的损失**：若某个周期通过筛选的永续合约少于 `MIN_CROSS_SECTION`，就会删除整个周期；该时点原本符合条件的每个永续合约也会一起失去该行，因此损失发生在各自历史区间中部，而非开头。样本早期，大多数永续合约仍在预热，许多周期都会因此被删除。若只声明窗口，就会把横截面筛选造成的损失误报为 18 个 symbol 同时出现无法解释的缺口。

# %%
LEADING_BUDGET = max(w for family in W.values() for w in family.values())
print(
    f"leading budget {LEADING_BUDGET} periods = the longest trailing window the null policy "
    f"waits for; below that, fewer than {MIN_CROSS_SECTION} perpetuals are eligible and the "
    "period is dropped for all of them"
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
        "leading": (LEADING_BUDGET, "the longest trailing symbol feature filling"),
        "interior": (None, f"a period with fewer than {MIN_CROSS_SECTION} eligible perpetuals"),
        "trailing": (None, f"a period with fewer than {MIN_CROSS_SECTION} eligible perpetuals"),
    },
)
render_quality_report(report)

# %% [markdown]
# 上述声明都可以检验，下方就是核验方法。主要原因及其连带影响是一条因果链，而非两个独立原因。**若结算时点缺少溢价指数，该时点会使所有回看窗口跨越它的溢价特征都变为空值**——缺失一个观测会损失连续 90 个周期，而非仅一行；当足够多的永续合约同时受到影响时，该时点的有效合约数会低于 `MIN_CROSS_SECTION`，于是整个时点都会被删除，包括自身溢价完整的合约。因此，损失会表现为十八个合约区间内部的缺口。另一个可能原因是价格 bar 缺口：第 B 节统计的缺口会使后续各窗口重新预热，因此其后 90 个周期内的键也会因此缺失。下方核验会先单独统计这一类，再归因其余缺失。

# %%
sessions = panel.select("timestamp").unique().sort("timestamp").with_row_index("i")
missing_at = (
    report["missing_classified"].filter(pl.col("where") != "leading").join(sessions, on="timestamp")
)
bars = (
    panel.filter(pl.col("close").is_not_null())
    .select("symbol", "timestamp")
    .join(sessions, on="timestamp")
)
behind = (
    missing_at.join(bars, on="symbol", suffix="_b")
    .filter(pl.col("i_b").is_between(pl.col("i") - LEADING_BUDGET, pl.col("i") - 1))
    .group_by(["symbol", "i"])
    .len()
)
bar_gap = behind.filter(pl.col("len") < LEADING_BUDGET).select("symbol", "i")
print(
    f"price bars behind: {bar_gap.height:,} of {missing_at.height:,} keys have a gap in the panel "
    f"within the {LEADING_BUDGET} periods before them"
)

no_premium = (
    panel.filter(pl.col("premium_index_close").is_null())
    .select("symbol", "timestamp")
    .join(sessions, on="timestamp")
)
shadow = (
    no_premium.select(
        "symbol", pl.int_ranges(pl.col("i"), pl.col("i") + LEADING_BUDGET + 1).alias("i")
    )
    .explode("i")
    .unique()
)
dropped_period = missing_at.join(features.select("timestamp").unique(), on="timestamp", how="anti")
attributed = pl.concat(
    [
        dropped_period.select("symbol", "timestamp"),
        missing_at.join(shadow, on=["symbol", "i"], how="semi").select("symbol", "timestamp"),
    ]
).unique()
after_bar_gap = missing_at.join(bar_gap, on=["symbol", "i"], how="semi").select(
    "symbol", "timestamp"
)
unexplained = missing_at.height - pl.concat([attributed, after_bar_gap]).unique().height
print(
    f"of {missing_at.height:,} missing keys outside the warmup, {attributed.height:,} "
    f"({attributed.height / missing_at.height:.2%}) sit within {LEADING_BUDGET} periods of a "
    f"settlement with no premium index, or on a period the cross-section filter dropped as a "
    f"consequence; {after_bar_gap.join(attributed, on=['symbol', 'timestamp'], how='anti').height:,} "
    f"more follow a gap in the price bars; {unexplained:,} are accounted for by none of these"
)

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 核验结论
#
# **标签声明的键覆盖率为 91.60%；未覆盖部分有一个主要原因及其连带影响，另有价格 bar 缺口。**其中 1,710 个键属于预热期：19 个永续合约都恰好缺少 90 个周期，即空值策略等待的最长历史回看窗口，且没有任何合约缺失更多。其余 7,390 个位于某个永续合约自身历史区间内或之后。**其中 720 个键发生在价格 bar 缺口之后**——第 B 节统计的八次中断；每次中断后所有窗口都会重新预热，而非跨越缺口读取。上方核验会先分离这一类，再归因其余缺失。
#
# 其余大部分缺失由溢价指数造成。某个结算时点缺少溢价值，会使向前回看 90 个周期的溢价特征都为空；因此，一个缺失值造成的是一段连续损失，而非单行损失。当同时受影响的永续合约足够多时，该时点会低于 `MIN_CROSS_SECTION` 并对所有合约整体删除，包括自身溢价正常的合约。**这解释了 7,390 个缺失键中的 5,642 个**；这两种影响大量重叠，因为第二种是第一种的连带结果，而非独立原因。
#
# **剩余 1,028 个键，占标签范围的 0.9%，无法由上述原因解释。**本 notebook 会保留并报告这一数字，而不是为其找理由。将窗口加宽至 132 或 180 个周期，剩余比例变化不到半个百分点，因此它们并非由更长窗口造成的影响；其原因尚未确定，规模小到不会改变交叉验证折或排序，但仍值得报告。若不打印残差，也就没人会注意到它是否增长。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# - **构建特征前先转换时间戳。**数据提供方使用 bar 开盘时间标记数据；特征应标记为数据变得可知的时点。此处的每次移位、连接和窗口都依赖这一决定，`02_labels` 也采用相同约定。
# - **编写特征前先声明时间约定。**登记表在配置中固定各特征系列的回看窗口和滞后；预热期断言和时间示意图都读取这些数值，而非从代码中重新推导。
# - **通过构造而非检查来确定留出边界。**屏蔽留出集后重建整个面板，并比较每一列，可以检出跨样本拟合的变换，而无需事先知道应该检查哪个变换。
# - **对交易所失真处理的数值进行标准化。**已结算费率受到上下限约束，且存在尖峰；其滚动 z-score 和在结算时点内的位置可跨 symbol 和市场状态比较，这种差异导致的持续性会在 F6 中体现。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 投资范围是固定的 19-symbol 研究面板，而非基于时点流动性的排序；`01_feasibility_analysis` 已记录这一选择偏差，本 notebook 也继承了它。
# - 手续费档位在配置中是固定清单。若某个永续合约在样本期内切换档位，其中一段时间使用的档位就会不正确。
# - 资金费率在结算时点才可知，不能提前获知；因此，若策略要在结算前行动，只能使用溢价指数特征。
# - 此处的每个特征都是预先写定的规则。`04_model_based_features` 会增加由模型输出本身构成的特征，其规则由数据估计得到。
