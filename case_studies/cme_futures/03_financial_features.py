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
# <a id="cme-futures-feature-engineering"></a>
#
# # CME 期货：特征工程
#
# 期货面板有一个股票面板没有的特点：同一种商品在多个交割日期的价格会并列报价。这组价格构成**期限结构**，最接近到期的合约——**近月合约**——
# 与其后一个合约之间的价差就是 **carry**。做出仓位决策时即可观测 carry，而不必从历史收益中推断。本笔记本构建 carry，以及用于与之对照的动量、
# 波动率和日历特征族；说明每种特征使用的窗口和输入延迟，并展示它们都不会读取日期在决策时点或之后的结算数据。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 用同一日期报价的两个或三个合约构建 carry 和曲线形态，并理解为何价差要使用交易所实际结算的价格，而同一笔记本中的收益都要使用展期调整后的价格
# - 在编写计算代码之前，写明每个特征族会读取多少个过去时段，以及需要等待多久才能取得其输入
# - 仅在同一个决策日期**且**同一个合约位置内对产品排序，避免将近月 carry 与远月 carry 相互比较
# - 隐去较晚时段，重新构建整个矩阵并核对每个值都一致；这可以区分滚动计算的统计量与基于全样本拟合的统计量
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 教材对应内容、前置要求和产物
#
# 第 8 章第 8.1—8.6 节。本笔记本通过 `load_cme_futures()` 读取按时段对齐的日结算数据，每种产品包含三个期限；同时读取 `config/setup.yaml`。
# 写入 `features/financial.parquet` 及其 `.digest.json` 伴随文件；[`05_evaluation`](05_evaluation.ipynb) 会读取该文件，逐折检验其中是否有特征具有预测力；
# 从 [`06_linear`](06_linear.ipynb) 开始的模型笔记本会将它与标签合并为一个训练矩阵。[`04_model_based_features`](04_model_based_features.ipynb) 使用同一结算数据，
# 而非本文件；两组特征在模型阶段合并。

# %%
"""CME 期货：特征工程。"""

from datetime import date

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import yaml
from ml4t.engineer.features.momentum import rsi
from ml4t.engineer.features.regime import variance_ratio
from ml4t.engineer.features.volatility import yang_zhang_volatility
from plotly.subplots import make_subplots

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps
from case_studies.utils.feature_engineering import (
    EPS,
    assert_values_agree,
    assign_families,
    cross_sectional_percentile,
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
    trailing_return,
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_cme_futures
from utils.artifact_specs import resolve_label_horizon
from utils.paths import display_path, get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt, style_subplot_titles

apply_notebook_warning_policy()

CASE_DIR = get_case_study_dir("cme_futures")
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# `START_DATE` 是构建面板时采用的首个时段。若不设置，就使用加载器提供的全部历史数据；设置为某个日期会缩短窗口，适合快速查看最近几年，而非运行完整样本。

# %% tags=["parameters"]
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 所有窗口、参与排序的列映射、复合特征定义、板块映射、决策期限和留出边界都在 `config/setup.yaml` 中声明，并在此处绑定，
# 因此特征登记表、预热期断言和时序图都读取同一组数值。
#
# 其中两项设置决定了本笔记本其余内容的含义。**决策周期**是两次再平衡之间经过的结算时段数，它决定第 F 节的持续性图要观察多远：
# 如果某项特征的排序在下一次再平衡前已经衰减，那么无论它在计算当日的预测效果多好，都无法按该频率交易。**留出集**是特征选择不得读取的较晚时段区间；
# 第 D 节会在不使用这一区间的情况下重建整个矩阵，以证明此处结果并不依赖于曾经看过这些时段。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FEATURES = setup["features"]
FAMILIES = families_from_config(setup)
WINDOWS = FEATURES["windows"]
RANKED = FEATURES["ranked"]
LEVEL = FEATURES["thresholds"]
SECTOR = {p: g for g, ps in setup["universe"]["product_groups"].items() for p in ps}
SEASONAL = list(FEATURES["seasonal_sectors"])
PERIODS_PER_YEAR = setup["evaluation"]["periods_per_year"]
DECISION_CYCLE = int(
    resolve_label_horizon("cme_futures", setup["labels"]["primary"], setup).rstrip("Dd")
)
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
HOLDOUT_END = date.fromisoformat(setup["evaluation"]["holdout_end"])
# 有两个时段只有一个清算场所提供了结算文件，另一个没有；`setup.yaml` 说明具体是哪两个时段及原因。C.5 中的每个百分位数都按日期计算；
# 若只对单一清算场所的产品计算，所得结果无法与覆盖 30 种产品的百分位数比较，因此这两个时段都会被剔除。
EXCLUDED_SESSIONS = [
    date.fromisoformat(str(d)) for d in setup["universe"].get("excluded_sessions", [])
]

# 面板主键，以及每项截面统计量所采用的分组键。
ENTITY = ["product", "position"]
PANEL_KEY = ["product", "position", "timestamp"]
WITHIN_DATE = ["timestamp", "position"]

print(f"{len(FAMILIES)} feature families declared, {len(RANKED)} of their levels also ranked")
print(f"Decision cycle {DECISION_CYCLE} settlement sessions, so the strategy rebalances weekly")
print(f"Holdout {HOLDOUT_START} to {HOLDOUT_END}, which no selection in this notebook may read")

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 假设认为哪些因素应当包含信息
#
# 该假设关注截面和曲线形态：在涵盖股指、利率、能源、金属、货币、谷物和畜牧业的 30 种 CME 产品中，近月合约价格高于远月合约的产品，
# 会获得这种曲线形态所隐含的展期收益，并在随后一周继续取得这类收益。由此得到三点。
#
# **信号**是 carry，也是这里唯一不依赖历史收益的特征族。它由市场直接报价，因此完全不需要回看窗口；平滑值、z 分数和 carry 变化量用于判断今天的价差
# 对*该产品自身*而言是否异常，这与单纯判断价差是否较大是不同的主张。
#
# **条件变量**是动量和波动率。在期货研究文献中，carry 和趋势是不同的风险溢价，因此矩阵包含四种期限的收益、相应的风险调整版本、收益对应的离散度，
# 以及市场处于趋势还是反转状态。日历特征族不参与排序：它们说明读取谷物或取暖燃料曲线时处于一年中的哪个阶段，这由登记表的 `role` 列记录，
# 无法仅凭数值通过断言还原。
#
# **数据框架**使本案例研究有别于其他面板案例。每种产品在每个日期有三个期限的合约交易，近月 carry 与远月 carry 并非同一指标，
# 因此下方所有百分位数都在同一日期**且**同一合约位置内计算。若跨位置排序，就会把 ES 近月与 ES 第三月合约放在同一排序中，并把它们的差异误当作信息。
#
# 特征登记表在 `config/setup.yaml` 中声明，每个特征族一行。登记的滞后期都为零：结算价会在其日期对应时段收盘时发布，而决策在周五收盘时作出，
# 因此这里没有任何特征族需要等待输入发布。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "inputs", "lookback (bars)", "lag (bars)", "frame"]
)

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入与可观测性
#
# 每行对应一种产品、一个合约位置和一个交易时段。位置 0 是近月合约，1 是第二个合约，2 是第三个合约。每行有两种价格序列，分别回答不同问题。
# `adj_close` 是展期调整价格，因此收益可以跨过展期而不包含合约更换带来的跳变；`raw_close` 是交易所实际结算的价格，因此两个期限之间的价差
# 衡量的是当日曲线，而非各自调整后序列中累积的展期历史。
#
# 结算价小于或等于零时，不能用它作比率分母。WTI 在 2020-04-20 的结算价为负；若不处理，包含这一行的每个窗口都会被它影响，产生符号错误的收益
# 和数值不当的波动率。在此处将其一次性置为 null，是本笔记本其余部分沿用的唯一数据处理规则。

# %%
PRICES = ["adj_open", "adj_high", "adj_low", "adj_close", "raw_close"]
bars = (
    load_cme_futures(products=sorted(SECTOR))
    .rename({"session_date": "timestamp", "tenor": "position"})
    .filter(~pl.col("timestamp").is_in(EXCLUDED_SESSIONS))
    .with_columns(pl.when(pl.col(c) > 0).then(pl.col(c)).otherwise(None).alias(c) for c in PRICES)
    .sort([*ENTITY, "timestamp"])
)
if START_DATE is not None:
    bars = bars.filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())

print(f"{len(bars):,} bars over {bars['product'].n_unique()} products at 3 contract positions")
print(f"{bars['timestamp'].min()} to {bars['timestamp'].max()}")

# %% [markdown]
# 在计算任何特征之前，先查看资产池很有必要，因为下方的截面特征族会在每个日期对这 30 种产品进行相互排序。板块分组来自 `config/setup.yaml`，
# 最后一列是每个时段成交的近月合约数量的中位数。
#
# 其中两点会影响后续工作。七个板块的规模不同，从 3 种产品到 6 种不等，因此 C.5 的板块内排序是较粗的统计量。流动性也远不均匀：
# 国债和股指曲线每个时段的成交量以数十万张合约计，而畜牧业曲线以数万张计。因此，将全部 30 种产品视为都能以同等规模成交的排序策略，
# 是第 18 章成本分析需要检验的假设，而不是本阶段已经证实的事实。

# %%
(
    bars.filter(pl.col("position") == 0)
    .with_columns(pl.col("product").replace_strict(SECTOR, default="unknown").alias("sector"))
    .group_by("sector")
    .agg(
        pl.col("product").unique().sort().str.join(", ").alias("products"),
        pl.col("timestamp").min().alias("first session"),
        pl.col("timestamp").max().alias("last session"),
        pl.col("volume").median().cast(pl.Int64).alias("median front-month volume"),
    )
    .sort("median front-month volume", descending=True)
)

# %% [markdown]
# <a id="c-feature-construction-one-subsection-per-family"></a>
#
# ## C. 特征构建：每个特征族各占一个小节
#
# <a id="c1-term-structure"></a>
#
# ### C.1 期限结构
#
# Carry 表示近月合约结算价高于次近月合约的幅度，占近月价格的比例，再乘以 12：
#
# $$c_{p,t} = 12 \times \frac{F^{(0)}_{p,t} - F^{(1)}_{p,t}}{F^{(0)}_{p,t}}$$
#
# 其中上标表示合约位置，$F^{(0)}$ 是近月合约，$F^{(1)}$ 是次近月合约。近月合约价格高于远月合约时，carry 在 **backwardation** 状态下为正；
# 近月合约价格更低时，carry 在 **contango** 状态下为负。
#
# 乘以 12 可以把月度价差年化；这 30 种产品中有 4 种能源曲线确实按月挂牌合约。其余 26 种按季度或不规则周期挂牌，因此对它们而言，12 只是尺度因子，
# 不是年化率。所有产品、所有日期乘的都是同一个常数，所以不会改变排序或 z 分数；但它不能使能源曲线的 carry 水平与国债曲线具有可比性，
# 这也是 C.5 还要在各自板块内对 carry 排序的原因。
#
# 曲率是三个期限之间的二阶差分：曲线可以处于 backwardation 状态，同时仍然弯曲；两者分别说明曲线压力所在的位置和形态。每种指标在每个产品日期上
# 只有一个值，供三个合约位置共享；由于 B 节所述原因，两者都读取 `raw_close`。
#
# 下方的平滑、z 分数和变化量窗口覆盖曲线实际报价的交易时段，而非面板中的每个时段。若某个产品日期没有第二个合约成交，就没有 carry；
# 若保留该日期作为缺口，其后三周的平滑水平都会变成 null。`build_features` 中的左连接会将这些日期补回，并把 carry 设为 null。z 分数截断在五个标准差。
# Carry 作为水平值保留且不参与排序，因此截断限制的是模型读取的数值，以及 C.5 中交互分数相乘的数值，避免单次结算使比率在某几周大幅偏离。
#
# 这两种指标都没有可直接调用的库函数。`ml4t.engineer.features` 提供单条价格序列的统计量，而期限结构是同时点不同序列之间的关系，
# 因此本小节是笔记本中唯一在本地构造、而非从库中导入的特征。


# %%
def term_structure(bars: pl.DataFrame) -> pl.DataFrame:
    """按产品日期计算 carry、曲率及各自相对于该产品的异常程度。"""
    smoothing = WINDOWS["carry_smoothing"]
    curve = (
        bars.filter(pl.col("position") <= 2)
        .pivot(on="position", index=["product", "timestamp"], values="raw_close")
        .rename({"0": "c0", "1": "c1", "2": "c2"})
        .sort(["product", "timestamp"])
        .with_columns(
            ((pl.col("c0") - pl.col("c1")) / pl.col("c0") * 12).alias("carry_pct"),
            ((pl.col("c0") - 2 * pl.col("c1") + pl.col("c2")) / pl.col("c1")).alias(
                "curve_curvature_norm"
            ),
        )
        .drop_nulls("carry_pct")
    )
    band = LEVEL["carry_regime_band"]
    curve = curve.with_columns(
        pl.col("carry_pct").rolling_mean(smoothing).over("product").alias("carry_21d"),
        pl.col("curve_curvature_norm")
        .rolling_mean(smoothing)
        .over("product")
        .alias(f"curvature_{smoothing}d"),
        pl.when(pl.col("carry_pct") > band)
        .then(1)
        .when(pl.col("carry_pct") < -band)
        .then(-1)
        .otherwise(0)
        .cast(pl.Int32)
        .alias("carry_regime_num"),
    )
    return curve.with_columns(
        *[
            (pl.col("carry_21d") - pl.col("carry_21d").shift(w).over("product")).alias(
                f"carry_momentum_{w}d"
            )
            for w in WINDOWS["carry_momentum"]
        ],
        *[
            rolling_zscore("carry_21d", w, "product").clip(-5.0, 5.0).alias(f"carry_zscore_{w}d")
            for w in WINDOWS["carry_zscore"]
        ],
    ).drop("c0", "c1", "c2")


# %% [markdown]
# <a id="c2-momentum-risk-adjusted-momentum-and-volatility"></a>
#
# ### C.2 动量、风险调整动量与波动率
#
# 滚动收益、波动率和 Sharpe 特征块使用共享实现；此处传入本面板的实体键，使 shift 表示“该产品在该合约位置的前一个时段”，
# 而不是“文件中的上一行”。共享实现确保 `sharpe_126d` 在各案例中含义一致：它是平均对数收益除以自身离散度后年化，
# 而非用某个窗口的收益除以另一窗口的波动率。
#
# 本地构造的特征是期货特有的。跳月动量窗口从 $t-252$ 到 $t-21$，通过价格相除而非收益相减来计算，因为收益会复利累积。Yang-Zhang 估计量与
# 收盘到收盘估计量并列保留，因为期货合约的隔夜跳空是真实价格变动，收盘到收盘估计量无法捕捉。方差比判断近期路径是趋势还是反转，
# 这是对市场状态的描述，而非风险水平。
#
# 两个波动率窗口比值都封顶为 10。平静时期可能使分母窗口的波动率接近零；封顶可以限制由此产生的数值，同时保留该行。


# %%
def price_features(bars: pl.DataFrame) -> pl.DataFrame:
    """根据单个合约自身价格历史计算的所有特征。"""
    vol = WINDOWS["volatility"]
    horizons = WINDOWS["momentum"]
    vr = WINDOWS["variance_ratio"]
    df = momentum_volatility_block(
        bars,
        entity=ENTITY,
        price="adj_close",
        return_windows=horizons,
        volatility_windows=vol,
        periods_per_year=PERIODS_PER_YEAR,
    )
    held = pl.col("adj_close").shift(WINDOWS["skip_recent"]).over(ENTITY)
    start = pl.col("adj_close").shift(WINDOWS["skip_start"]).over(ENTITY)
    return df.with_columns(
        trailing_return("adj_close", WINDOWS["short_return"], ENTITY).alias("ret_5d"),
        (held / start.clip(lower_bound=EPS) - 1).alias("skip_month_mom"),
        (pl.col(f"vol_{vol[0]}d") / pl.col(f"vol_{vol[1]}d").clip(lower_bound=EPS))
        .clip(upper_bound=10.0)
        .alias("vol_ratio_short"),
        (pl.col(f"vol_{vol[1]}d") / pl.col(f"vol_{vol[2]}d").clip(lower_bound=EPS))
        .clip(upper_bound=10.0)
        .alias("vol_ratio_medium"),
        yang_zhang_volatility(
            "adj_open",
            "adj_high",
            "adj_low",
            "adj_close",
            period=WINDOWS["yang_zhang"],
            annualize=True,
        )
        .over(ENTITY)
        .alias(f"vol_yz_{WINDOWS['yang_zhang']}d"),
        variance_ratio("adj_close", periods=[vr["horizon"]], window=vr["window"])[
            f"vr_{vr['horizon']}"
        ]
        .over(ENTITY)
        .alias(f"vr_{vr['window']}d"),
        *[
            pl.col(f"ret_{h}d").sign().cast(pl.Int32).alias(f"ts_mom_{h}d")
            for h in WINDOWS["trend_sign"]
        ],
    ).with_columns(
        (pl.col(f"ret_{a}d") - pl.col(f"ret_{b}d")).alias(f"mom_accel_{name}")
        for name, a, b in zip(("short", "medium", "long"), horizons[:-1], horizons[1:], strict=True)
    )


# %% [markdown]
# <a id="c3-trend-and-range"></a>
#
# ### C.3 趋势与区间
#
# 本组特征描述合约价格相对于自身移动平均线和 52 周高低点的位置。`rsi_14` 来自 `ml4t.engineer.features.momentum`，该函数对价格应用 Wilder 递归平滑；
# 对相同涨跌幅使用简单移动平均会得到另一种同名振荡指标。读者把某个列名从一章沿用到另一章时，也是在沿用一个关于该指标定义的主张。
#
# 这些库函数在窗口尚未填满时会返回 NaN，而 polars 将 NaN 视为数值而非缺失值：对这类列排序会把所有预热行排在截面顶部。此处将它们转换为 null，
# 使 D.2 的审计和 C.5 的百分位数与矩阵其余部分采用相同的缺失值处理方式。


# %%
LIBRARY_NAN = ["rsi_14", "vol_yz_21d", "vr_63d"]


def trend_and_range(df: pl.DataFrame) -> pl.DataFrame:
    """价格相对于自身移动平均线、极值和有界振荡指标的位置。"""
    close = pl.col("adj_close")
    return df.with_columns(
        *[
            (close / close.rolling_mean(p).over(ENTITY)).alias(f"ma_ratio_{p}")
            for p in WINDOWS["moving_average"]
        ],
        (close / close.rolling_max(WINDOWS["high"]).over(ENTITY)).alias("dist_from_52w_high"),
        (close / close.rolling_min(WINDOWS["low"]).over(ENTITY)).alias("dist_from_6m_low"),
        rsi("adj_close", period=WINDOWS["rsi"]).over(ENTITY).alias(f"rsi_{WINDOWS['rsi']}"),
    ).with_columns(pl.col(LIBRARY_NAN).fill_nan(None))


# %% [markdown]
# <a id="c4-calendar-and-season"></a>
#
# ### C.4 日历与季节性
#
# 月份被编码为圆上的一个点，而非整数，因此 12 月紧邻 1 月，而不会与之相差 11 个单位。季节性标记和板块映射读取自配置文件中的产品分组，
# 资产池也由此定义；展期周标记指示一个月的最后一个日历周，此时按月度周期挂牌的 CME 合约正在展期，近月合约的流动性逐渐变薄。


# %%
def calendar_features(df: pl.DataFrame) -> pl.DataFrame:
    """每个交易时段位于一年中的哪个阶段，以及展期周期中的哪个位置。"""
    angle = 2 * np.pi * pl.col("timestamp").dt.month().cast(pl.Float64) / 12
    sector = pl.col("product").replace_strict(SECTOR, default="unknown")
    return df.with_columns(
        angle.sin().alias("month_sin"),
        angle.cos().alias("month_cos"),
        (pl.col("timestamp").dt.ordinal_day().cast(pl.Float64) / 365.25).alias("day_of_year_norm"),
        pl.col("timestamp").dt.quarter().cast(pl.Float64).alias("quarter"),
        sector.is_in(SEASONAL).cast(pl.Float64).alias("is_seasonal_sector"),
        (pl.col("timestamp").dt.day() >= LEVEL["roll_proximity_day"])
        .cast(pl.Float64)
        .alias("roll_proximity"),
    )


# %% [markdown]
# <a id="c5-cross-sectional-position-and-composites"></a>
#
# ### C.5 截面位置与复合特征
#
# 多空策略只能依据相对位置采取行动，因此上方 11 个水平指标还会转换为其在同一决策日期、同一合约位置内的百分位数。排序时使用样本数加一作分母，
# 使最高排名产品不落在边界上，并将映射范围限制在 $(0, 100)$ 内，而不是用排名除以其自身最大值。
#
# Carry 还会在各自板块内排序：黄金 carry 与天然气 carry 的差异，大于它们各自与所属板块中位数的差异，因此不作板块内调整的排序会被产品所属板块主导。
#
# 复合特征对已处于同一尺度的百分位数取平均；`carry_mom_composite` 表达了本研究假设——曲线信号与趋势一致时，产品更有吸引力。`ls_signal` 将该分数划分为不同区间；
# 分数为 null 的位置也保留为 null，而非设为零：平坦信号与没有信号是两回事，模型若两者都收到零值，就无法将它们区分开。
#
# 另两个分数以不同方式使用该复合分数。`risk_adj_score` 将其除以波动率百分位数，因此达到相同相对位置时，离散度较小的产品得分更高。
# 分母中加上的 10 限制了这种差异：某日期中最平静产品的百分位数接近零，若只除以该百分位数，一个平静产品就会主导整个排序。
#
# `carry_mom_interaction` 将 carry 的 z 分数乘以动量百分位数。百分位数始终为正，因此乘积保留 z 分数的符号，只改变其幅度：产品动量排名高时，异常 carry 读数的权重更大；
# 动量排名低时，权重更小。它是用一个信号缩放另一个信号，而非检验二者是否指向同一方向；上方的 `carry_mom_composite` 才进行后者。


# %%
def cross_sectional(df: pl.DataFrame) -> pl.DataFrame:
    """在决策日期和合约位置内计算的百分位数。"""
    ranked = df.with_columns(
        cross_sectional_percentile(source, WITHIN_DATE).alias(name)
        for source, name in RANKED.items()
    )
    sector = pl.col("product").replace_strict(SECTOR, default="unknown").alias("_sector")
    return (
        ranked.with_columns(sector)
        .with_columns(
            cross_sectional_percentile("carry_pct", [*WITHIN_DATE, "_sector"]).alias(
                "carry_rank_sector"
            )
        )
        .drop("_sector")
    )


# %%
def composite_features(df: pl.DataFrame) -> pl.DataFrame:
    """以百分位数构建、且与百分位数处于同一尺度的分数。"""
    df = df.with_columns(
        (pl.sum_horizontal(cols, ignore_nulls=False) / len(cols)).alias(name)
        for name, cols in FEATURES["composites"].items()
    )
    score = pl.col("carry_mom_composite")
    return df.with_columns(
        ((pl.col("carry_rank") + pl.col("momentum_composite")) / 2).alias("carry_mom_composite")
    ).with_columns(
        (score / (pl.col("vol_rank") + 10)).alias("risk_adj_score"),
        (pl.col("carry_zscore_63d") * pl.col("momentum_composite")).alias("carry_mom_interaction"),
        pl.when(score.is_null())
        .then(None)
        .when(score > LEVEL["signal_long"])
        .then(1)
        .when(score < LEVEL["signal_short"])
        .then(-1)
        .otherwise(0)
        .cast(pl.Int32)
        .alias("ls_signal"),
    )


# %% [markdown]
# 五个小节合并为一个函数，因此 D.3 可以在较短面板上重新运行整套构造并作比较。在排序前，Carry 会连接到全部三个合约位置，
# 因为百分位数取决于用于计算它的截面，而连接操作决定了截面中包含哪些产品。


# %%
def build_features(bars: pl.DataFrame) -> pl.DataFrame:
    """按依赖顺序构建 carry、价格、日历、百分位和复合特征族。"""
    return (
        bars.pipe(price_features)
        .pipe(trend_and_range)
        .pipe(calendar_features)
        .join(term_structure(bars), on=["product", "timestamp"], how="left")
        .pipe(cross_sectional)
        .pipe(composite_features)
    )


built = build_features(bars)
EXCLUDED = {*bars.columns, "log_return"}
feature_cols = sorted(c for c in built.columns if c not in EXCLUDED)
print(f"{len(built):,} rows carrying {len(feature_cols)} features")

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时序约定
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 各种构造读取什么数据
#
# 上方出现了四种运算。**滚动窗口**——包括每种收益、波动率、移动平均、极值、振荡指标和 carry z 分数——以本行结束，
# 并在单个产品和合约位置内向过去回看固定数量的时段。**shift** 只读取同一序列中恰好早一行。**同一时点关系**——carry 和曲率——
# 只读取同一产品在同一日期报价的两个或三个期限，不读取任何其他日期。**截面统计量**——12 个百分位数——通过 `.over(["timestamp", "position"])` 计算，
# 因而会读取该日期、该合约位置上所有有报价的产品，不读取更早或更晚日期的数据。
#
# 这四类运算都没有经过拟合：此处没有任何边界、缩放器或编码器的参数先在全体样本上估计、再应用于每一行。D.2 检查窗口，D.3 一次检查全部四类运算。
#
# <a id="d2-warmup"></a>
#
# ### D.2 预热期
#
# 滚动窗口在积累足够时段之前无法产生数值。审计会检查所需长度，而非仅作描述：如果某列在窗口尚未填满时就有值，便是读取了不存在的时段，
# 审计会针对这一错误触发异常。
#
# 两项审计基于不同的数据框计数，面板键决定了这一点。收益是单个合约的统计量，按该合约自身的时段计数。Carry 是产品曲线的统计量，
# 按该曲线有报价的产品日期计数：若某产品的第二个合约晚于近月合约才开始交易，在那之前就完全没有 carry；如果从近月合约的首个时段开始计算 carry z 分数，
# 就会错误地报告说在价差尚不存在、无从平滑之前，预热期已经结束。

# %%
warmup_audit(
    built,
    {
        "ret_252d": 252,
        "skip_month_mom": 252,
        "sharpe_252d": 252,
        "dist_from_52w_high": 252,
        "ma_ratio_200": 200,
        "vol_126d": 126,
        "vr_63d": 63,
        "vol_yz_21d": 21,
        "rsi_14": 14,
    },
    entity=ENTITY,
)

# %%
warmup_audit(
    term_structure(bars),
    {"carry_zscore_126d": 146, "carry_zscore_63d": 83, "carry_momentum_21d": 42, "carry_21d": 21},
    entity="product",
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 隐去留出集不改变结果
#
# 滚动、同一时点和日期内统计量有一个值得直接检验的共同性质：在留出集之前截止的面板上重新计算后，两份面板共有行上的数值应保持一致。
# 在整列上拟合的参数则不具备这一性质，因为截断数据列会改变参数，并随之改变应用该参数的每一行。比较两次构建结果可以一次检验所有输出列，
# 而不依赖事先有人标记出哪些变换经过拟合。一侧有值而另一侧为 null，也计作差异。

# %%
seal = assert_values_agree(
    built.filter(pl.col("timestamp") < HOLDOUT_START),
    build_features(bars.filter(pl.col("timestamp") < HOLDOUT_START)),
    columns=feature_cols,
    keys=PANEL_KEY,
)
seal.filter(pl.col("column").is_in(["carry_zscore_126d", "mom_rank_252d", "carry_rank_sector"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 矩阵组装与覆盖率
#
# 面板键为 `product` + `position` + `timestamp`。加载器提供的其余内容都不纳入特征矩阵：
# - 两组 OHLC、成交量、展期乘数和时段元数据均被排除，因为如果模型拿到与标签同源的同期结算价，就等于读取了自己的答案。`log_return` 也一并排除，
#   因为它只是波动率特征族进行标准化时用到的中间量，并非特征。
#
# 缺失值规则只应用一次：两个最短窗口特征——一个月收益和一个月波动率——都完成预热后才保留该行。更长窗口的特征会在此后陆续补齐，F1 展示了这一点。
#
# 此处还会截取近月合约切片。Carry 每个产品日期只有一个值，因此展示 carry 截面的图会读取该切片，而非整个矩阵；原因如 A 节所述：
# 跨合约位置排序是在 90 个合约中排序，而决策实际针对的是 30 种产品。

# %%
features = (
    built.select([*PANEL_KEY, *feature_cols])
    .drop_nulls(subset=["ret_21d", "vol_21d"])
    .sort(PANEL_KEY)
)
assert features.select(PANEL_KEY).is_duplicated().sum() == 0, "duplicate panel key"
front = features.filter(pl.col("position") == 0)
assignment = assign_families(feature_cols, FAMILIES)
register_frame(FAMILIES, feature_cols).select(["family", "columns", "role", "representation"])

# %% [markdown] tags=["results"]
# 矩阵包含 **62 个特征**，共 **310,866 行**，覆盖 **30 种产品**和三个合约位置，时间范围为 **2011-02-01** 至 **2025-12-31**。
# 缺失值规则剔除了 **1,912 行**。超过 **2011-12-21** 的预热边界后，任一月份覆盖率最低的特征族为期限结构，覆盖率为 **0.906**：
# carry 需要第二个挂牌合约，曲率需要第三个，因此只挂牌近月和次近月的产品无法在面板中计算曲率。

# %% [markdown]
# 下方的预热边界取自登记表中的最长回看窗口，从面板首个时段向前计数；到这一天，所有已声明窗口都已积累所需时段数。
# 这个日期说明的是窗口预热，而非覆盖率。若某产品的第二或第三个合约晚于近月合约才挂牌，越过该边界后仍然没有 carry 或曲率，
# 因此下方覆盖率最低的特征族仍低于 1。

# %%
sessions = bars["timestamp"].unique().sort()
WARMUP_END = sessions[max(f.lookback for f in FAMILIES)]
coverage = family_coverage(features, assignment, every="1mo")
floor = coverage.filter(pl.col("timestamp") >= WARMUP_END)
thinnest = min(((floor[c].min(), c) for c in set(assignment.values())), key=lambda t: t[0])
print(
    f"{len(feature_cols)} features, {len(features):,} rows, {features['product'].n_unique()} products"
)
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}, warmup ends {WARMUP_END}")
print(f"{len(built) - len(features):,} rows dropped by the null policy")
print(f"thinnest family-month past warmup {thinnest[0]:.3f}, which is {thinnest[1]}")

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 随时间变化的覆盖率
#
# 边界之前，复合特征按构造必为空：基于一年期收益百分位数计算的分数，只有一年期收益已经存在时才可能生成。坐标轴覆盖 0 到 1 的完整范围，
# 标记的边界是最长已声明窗口积累足够时段的日期。边界以上剩余的缺失不是预热不足，而是面板本身的情况——某个期限在某日期没有挂牌，就没有价差可测；
# 因此期限结构是唯一明显低于 1 的特征族。

# %%
plot_coverage_through_time(
    coverage,
    warmup_boundary=WARMUP_END,
    title="Long-window families fill in over the first year",
    subtitle="Monthly non-null share per feature family",
    alt=(
        "Line chart of non-null share by feature family by month, on a y-axis running from "
        "zero to one. The composite and cross-sectional families sit at zero until the end of "
        "2011 and then jump to near one at the marked warmup boundary. Every other family "
        "rises through 2011 and all of them then sit between about 0.9 and one for the rest of "
        "the sample. Term structure is the lowest and the only visibly ragged one, running "
        "around 0.94; the calendar family sits flat at one and the rest are close to it."
    ),
)

# %% [markdown]
# <a id="f4-the-timing-contract"></a>
#
# ### F4. 时序约定

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="settlement sessions",
    title="Every family reads prices that have already settled",
    subtitle="Register lookback per family; a gap at the right edge is a lag",
    alt=(
        "Horizontal bars, one per feature family, each extending leftward from the decision "
        "line by that family's lookback: 252 sessions for momentum, risk-adjusted momentum, "
        "trend and range, the cross-sectional percentiles and the composites, 146 for term "
        "structure, 126 for volatility and one for the calendar family. Every bar reaches the "
        "decision line, so none of them is drawn with a gap at its right-hand end."
    ),
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征表现
#
# 四项性质决定这个矩阵是否可用：各特征的数值尺度、截面内是否存在足够差异来排序、多少特征只是同一排序的不同名称，以及特征值能持续多久。
# `05_evaluation` 会逐折检验矩阵中的特征是否具有预测力。
#
# <a id="f2-feature-distributions"></a>
#
# ### F2. 特征分布
#
# Carry 特征族按读者实际评估时使用的尺度展示：原始价差、平滑后的水平值、价差变化、相对于自身历史的位置，以及两种排序结果。同一指标用水平值和百分位数表示时，
# 看起来截然不同；这正是同时保留两种表示的原因。
#
# 百分位数的分布呈梳齿状而非平滑曲线，这一现象值得解读，而非忽略。对 30 种产品计算的百分位数只能取 30 个值，因此截面规模较小时直方图会呈锯齿状；
# 板块内排序只覆盖 3 到 6 种产品，更只会形成少数几个离散的齿峰，中间没有其他取值。

# %%
plot_feature_distributions(
    features,
    [
        "carry_pct",
        "carry_21d",
        "carry_momentum_21d",
        "carry_zscore_63d",
        "carry_rank",
        "carry_rank_sector",
    ],
    title="The same carry is a spike in level and a spread in percentile",
    subtitle="Carry family across all product-sessions, display tails clipped",
    alt=(
        "Six histograms in two rows. The three level features - the raw carry spread, its "
        "smoothed version and its one-month change - are all sharply peaked at zero with long "
        "thin tails to either side. The 63-session z-score below them is a broad, roughly "
        "symmetric bell spanning about minus three to three. The two percentiles spread across "
        "their whole range instead, both of them combed into discrete teeth: the unconditional "
        "ranking has teeth across the full zero-to-one-hundred axis with the tallest at either "
        "end, and the within-sector one is reduced to a few tall spikes because a sector holds "
        "only three to six products to rank within."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 随时间变化的截面离散度
#
# 截面策略需要产品之间存在差异。如果某日的区间收窄至零，无论 carry 的平均水平如何，都没有可供排序的对象。本图读取 E 节截取的近月合约切片。

# %%
plot_cross_sectional_dispersion(
    front,
    "carry_pct",
    every="1mo",
    title="The cross-section of carry never collapses to one view",
    subtitle="Interdecile band of front-month carry, by month",
    alt=(
        "Shaded band of the 10th to 90th percentile of front-month carry by month, with the "
        "median drawn through it. The median stays close to zero throughout. The band spans "
        "roughly minus 0.15 to plus 0.15 in calm periods and never narrows to nothing; it "
        "reaches below minus 0.7 in 2020 and widens again through 2021 and 2022."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 冗余结构
#
# 先对特征排序，再计算它们之间的相关性，因此这里使用 Spearman 的 $\rho_s$；它回答的是两列承载的*排序*是否相同，而非数值是否相同。
# 以距离 $1 - |\rho_s|$ 聚类，会把对资产池排序相似的列归在一起，不受关系正负号影响。切分阈值用于筛查，而非证明：低于该阈值形成的簇，
# 提示应检查线性模型是否会相互依赖地估计其中各列的系数，而非独立估计。平均连接法依据平均距离合并，因此一个簇中也可能包含彼此相关性低于阈值的列对。
#
# 这里只说明矩阵结构，不会从矩阵中删除任何特征。`05_evaluation` 会分别检验每一列与标签的关系，并单独列出相关性超过同一阈值的列对。
# 两份清单都会在那里打印；对照阅读才能判断通过筛查的多个列代表多个发现，还是同一发现的不同名称。

# %%
CUT = 0.7
clusters = plot_redundancy_clusters(
    features,
    feature_cols,
    cut=CUT,
    title="One horizon is one ordering under several names",
    subtitle=r"Average linkage on $1 - |\rho_s|$, cut drawn at $|\rho_s| = 0.7$",
    alt=(
        "Dendrogram of every feature in the matrix. The clusters below the cut are horizon "
        "blocks that mix levels with their percentiles: the three-month return, its Sharpe, its "
        "sign and both of their percentiles join at very small distances, and the same happens "
        "at the six-month horizon, at the one-year horizon, and again for the carry level with "
        "its rank, its regime indicator and the long-short signal. The volatility windows form "
        "one cluster with the volatility percentile. The calendar features and the variance "
        "ratio attach only near the root, sharing an ordering with nothing else."
    ),
)

# %% [markdown] tags=["results"]
# 在 $|\rho_s| = 0.7$ 处切分冗余树后，**62 列**特征留下 **25 个簇**；因此矩阵中远超一半的列，都重复了其他列已经承载的排序信息。

# %%
print(f"{len(set(clusters.values()))} clusters over {len(feature_cols)} features at cut {CUT}")

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排序稳定性
#
# 左图展示的是特征本身而非收益的自相关，并延伸到四个决策周期——按本策略周五收盘再平衡的安排，即四周。如果特征值在下一次再平衡前已经衰减，
# 无论它在计算当日的预测效果多好，都无法支撑这一交易频率。相关性按每种产品估算，使用恰好相隔一个滞后期的日期对；再汇总为产品间中位数，
# 并以产品为单位计算自助法区间。若将所有产品日期对合并计算，只要不同产品处于不同水平，相关性就可能偏高，即使没有任何单个产品保持持续性。
#
# 右图对排序而非水平值提出同一问题：比较一次再平衡时的截面排序与下一次再平衡时的排序。由于 E 节所述原因，两幅图都读取近月合约切片。

# %% [markdown]
# 再平衡日期由回测使用的同一解析器生成，并依据本案例声明的频率和面板实际包含的时段确定，因此下方图表描述的正是策略实际采取行动的日期。
#
# 解析器会将频率转换为实际日期，而不是简单地向前数日；因此有必要查看 `weekly_friday_close` 的结果：每周的最后一个交易时段，
# 绝大多数周为周五，周五恰逢交易所假期时则为周四，样本末尾不完整的一周则取该周最后一个时段。下方打印各星期几的计数，正是为了说明这一点。

# %%
CADENCE = setup["decision"]["cadence"]
DECISION_DATES = resolve_rebalance_timestamps(
    features["timestamp"], CADENCE, calendar=setup["evaluation"]["calendar"]
).to_list()
by_weekday = (
    pl.Series(DECISION_DATES).dt.to_string("%A").value_counts().sort("count", descending=True)
)
print(f"{len(DECISION_DATES):,} {CADENCE} rebalances, {DECISION_DATES[0]} to {DECISION_DATES[-1]}")
print(", ".join(f"{r['']} {r['count']}" for r in by_weekday.iter_rows(named=True)))

plot_persistence(
    front,
    ["carry_pct", "carry_zscore_63d", "ret_63d", "vol_21d", "rsi_14"],
    entity="product",
    max_lag=4 * DECISION_CYCLE,
    decision_dates=DECISION_DATES,
    title="Carry's ordering is the least stable across rebalances",
    subtitle=f"Front month; median over products to {4 * DECISION_CYCLE} sessions",
    alt=(
        "Two panels. On the left, autocorrelation against lag: four of the five start near one "
        "and the raw carry starts near 0.8, and all of them decay over twenty sessions. The "
        "three-month return and the one-month volatility fall slowest, to roughly 0.6, while the "
        "carry z-score falls fastest and reaches zero; the raw carry drops steeply over the first "
        "ten sessions and then flattens near 0.27, and the oscillator ends near 0.2. The "
        "bootstrap ribbon is widest around the raw carry and around the carry z-score as it "
        "approaches zero, and narrow elsewhere. On the right, the cross-sectional rank "
        "correlation between consecutive weekly "
        "rebalances puts the one-month volatility highest at nearly one and the raw carry lowest "
        "at roughly 0.6, with the oscillator, the three-month return and the carry z-score "
        "between."
    ),
)

# %% [markdown]
# <a id="f7-two-signals-through-time"></a>
#
# ### F7. 两个信号随时间的变化
#
# 并列展示两个特征族，并按再平衡日期而非每个交易时段采样，因为策略从不读取的数值也就无法用于行动。图中选取原油和 S&P 500 e-mini，
# 因为它们处于展期周期的两端，分别为月度和季度周期；再加入一组产品只会在相同形态上增加曲线。
#
# Carry z 分数表示相对于产品自身近期历史的距离，因此有界并会回归零值；动量复合分数表示在其余 29 种产品中的相对位置，因此可能连续多年处于区间一端。
# 振荡信号和趋势信号需要不同的持有期限，这就是矩阵同时保留二者的原因。

# %%
KEY_PRODUCTS = {"CL": COLORS["blue"], "ES": COLORS["amber"]}
decisions = front.filter(pl.col("timestamp").is_in(DECISION_DATES)).sort("timestamp")
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Carry z-score against 63 sessions", "Momentum composite percentile"],
    vertical_spacing=0.1,
)
for product, color in KEY_PRODUCTS.items():
    series = decisions.filter(pl.col("product") == product)
    for row, column in ((1, "carry_zscore_63d"), (2, "momentum_composite")):
        fig.add_trace(
            go.Scatter(
                x=series["timestamp"].to_list(),
                y=series[column].to_list(),
                name=product,
                line=dict(width=1, color=color),
                showlegend=row == 1,
            ),
            row=row,
            col=1,
        )
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)
fig.add_hline(y=50, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
fig.update_layout(
    height=600, title_text="The carry z-score oscillates where the momentum percentile trends"
)
style_subplot_titles(fig)
show_plotly_with_alt(
    fig,
    "Two stacked time-series panels for crude oil and the E-mini S&P 500 from 2011 to 2025. The "
    "upper panel plots the carry z-score against 63 sessions: both series cross zero constantly, "
    "in rapid spikes reaching roughly plus or minus 4, with no sustained excursion. The lower "
    "panel plots the momentum composite percentile on a 0 to 100 scale against a dashed rule at "
    "50: both series move in long slow arcs that hold near the top or the bottom of the range "
    "for months at a time. The contrast between the two panels is the point.",
)

# %% [markdown]
# <a id="f8-the-curve-on-one-date"></a>
#
# ### F8. 单一日期的曲线
#
# 展示某次决策时整个资产池中的 carry，这正是策略实际排序的对象。所选日期是最近一次**再平衡**，当日全部 30 种产品都对 carry 所用的两个合约报价；
# 因而这是真正用于决策的截面，而非任意时段或不完整的资产池。
#
# 颜色对应配置文件中声明的市场状态区间。只有 carry 高于该区间上界时，产品才归为 backwardation；只有低于其负值时，才归为 contango；
# 两者之间都归为平坦状态，这样只相差一个最小变动价位的曲线就不会进入任一组。下方快照会按与坐标轴相同的尺度打印该区间，
# 纵轴的尺度正是一次排序必须承受的差异范围。

# %%
REGIME = {1: "backwardation", 0: "flat", -1: "contango"}
quoted = (
    front.filter(pl.col("timestamp").is_in(DECISION_DATES))
    .group_by("timestamp")
    .agg(pl.col("carry_pct").is_not_null().sum().alias("n"))
)
snapshot_date = quoted.filter(pl.col("n") == front["product"].n_unique())["timestamp"].max()
snapshot = front.filter(pl.col("timestamp") == snapshot_date).with_columns(
    pl.col("carry_regime_num").replace_strict(REGIME).alias("Regime")
)
counts = snapshot["Regime"].value_counts().sort("count", descending=True)
print(
    f"{snapshot_date:%A %Y-%m-%d}, regime band +/-{LEVEL['carry_regime_band']} on the carry scale"
)
print(", ".join(f"{r['Regime']} {r['count']}" for r in counts.iter_rows(named=True)))

fig = px.bar(
    snapshot.sort("carry_pct").to_pandas(),
    x="product",
    y="carry_pct",
    color="Regime",
    color_discrete_map={
        "backwardation": COLORS["positive"],
        "flat": COLORS["neutral"],
        "contango": COLORS["negative"],
    },
    title="Most curves sit close to flat, with one product at each extreme",
    labels={"carry_pct": "Carry", "product": "Product"},
)
fig.update_layout(height=400)
show_plotly_with_alt(
    fig,
    "Bar chart of carry on one date, one bar per product, sorted from most negative to most "
    "positive and coloured by regime. Lean hogs sits furthest into contango at the left and "
    "natural gas furthest into backwardation at the right, each roughly twice the size of any "
    "other bar. Between them the bars shrink to almost nothing, so most of the universe is close "
    "to flat and the two extremes carry the spread.",
)

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 输出
#
# parquet 文件会与一个伴随文件一同写出，其中记录数值摘要、行数、键列，以及构建它所用数据的摘要。本阶段不读取任何上游案例产物，
# 因此伴随文件只记录实际加载的结算面板，并限定为本阶段实际使用的列和时间窗口——这回答了“这些数值由哪个市场数据版本生成”。摘要依据内容而非文件字节计算，
# 所以行顺序和 parquet 元数据不会改变摘要，而任何特征值变化都会改变它。登记表自身的哈希缺少这一性质：特征集的*名称*会进入登记表，特征集的*数值*则不会。
#
# [`05_evaluation`](05_evaluation.ipynb) 会直接打开该文件，并逐折筛查这些列是否有任何一列能预测标签。从 [`06_linear`](06_linear.ipynb) 开始的模型笔记本通过
# `load_modeling_dataset` 读取它；该函数将其与标签 parquet 和基于模型的特征合并，再向每个估计器提供同一个训练矩阵，从而确保它们都在相同的行上拟合。
# [`12_model_analysis`](12_model_analysis.ipynb) 也会直接打开该文件：梯度提升模型运行未留下可读取特征重要性的 booster，
# 因此该笔记本改为按这些列与线性模型预测值之间的相关性排序。

# %%
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=PANEL_KEY,
    written_by="case_studies/cme_futures/03_financial_features.py",
    inputs={"load_cme_futures": value_digest(bars.select([*PANEL_KEY, *PRICES, "volume"]))},
)
print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')}, digest {record['digest']}")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵包含什么，又缺少什么
#
# 对本阶段刚写出的文件有两个问题。第一个是各列包含什么：null 值、恰好为零的比例、极端值离主体有多远、是否有常量列。跨过某个阈值后需要给出解释，
# 但阈值本身并不能说明结论。
#
# 第二个问题无法仅凭 null 计数回答。**覆盖率以标签声明的键为基准，而非以该矩阵恰好包含的行数为基准。** 标签描述近月合约，因此比较对象是 `front`，
# 而非整个矩阵——远月位置是曲线特征的输入，本身不对应标签；若把它们也纳入，会将本来正确的矩阵中三分之二的行误报为多余行。
#
# 覆盖率低于该基准本身并不代表缺陷，因此矩阵会先声明哪些位置允许缺失。缺失值规则按 `(product, position)` 和该合约自身的结算记录计数；
# 当 21 时段收益及其波动率窗口都填满后，才保留该行。最终核验要回答的是剩余缺失：处于合约自身样本范围内、无法由窗口长度解释的键。

# %%
LEADING_BUDGET = WINDOWS["volatility"][0]
print(f"leading budget {LEADING_BUDGET} settlements = the ret_21d and vol_21d null policy")

report = quality_report(
    front,
    name="financial features (front contract)",
    key_columns=PANEL_KEY,
    expected=label_universe(CASE_DIR, keys=PANEL_KEY),
    keys=PANEL_KEY,
    entity=["product", "position"],
    session="timestamp",
    expected_missing={
        "leading": (LEADING_BUDGET, "the 21-settlement return and volatility warming up")
    },
)
render_quality_report(report)

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 核验结论
#
# **覆盖率达到标签声明键的 99.44%，全部缺口都是缺失值规则按预期产生的结果。** 630 个缺失键都位于合约首个特征行之前，30 种产品都恰好缺少 21 个结算时段，
# 没有任何产品缺失更多。这是 `ret_21d` 和 `vol_21d` 窗口尚未填满所致，正是上方缺失值规则规定不保留行的情形。合约自身的样本范围内没有缺失，
# 范围之后也没有缺失：**剩余缺失为零。**
#
# **165 个键有特征行而没有标签。** 这是相反的情形——每种产品历史末尾的结算行没有未来价格可计算前向收益，但滚动特征仍然定义明确。无标签的特征行不会被合并，
# 因此会保留而非删除；其数量与标签文件末尾缺失行数一致，是核对两个阶段对样本结束位置理解是否一致的最简便方法。
#
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# - **编写特征前先明确时序约定。** 登记表在配置中固定每个特征族的回看窗口和滞后期；预热期断言、时序图，以及读者可运行的审查都会读取这些数值，
#   而非从代码中重新推导。
# - **根据问题选择价格序列。** 两个期限之间的价差需要实际结算价，收益需要展期调整价。若两者都用同一序列，就会把展期历史误当成曲线形态。
# - **在决策所覆盖的范围内排序。** 对期限结构而言，该范围由日期*和*合约位置共同界定；跨位置计算百分位数会把不同工具相互比较。
# - **通过构建过程检验隔离，而非只靠检查。** 隐去较晚日期后重建面板并比较数值，可以捕捉任何跨全样本拟合的变换，包括此前无人标记出来的变换。
# - **建模前先读懂矩阵。** 分布、离散度、冗余和衰减都会限制特征用途：没有截面差异的特征无法排序；排序在再平衡周期内衰减的特征也无法按该频率交易。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - Carry 根据前两个合约位置计算，而二者的期限间隔取决于产品自身的挂牌周期：四种能源曲线相隔一个月，股指、国债和货币合约相隔三个月；
#   金属、谷物和畜牧业合约则相隔一到三个月，周期不规则，间隔也会在年内变化。所有产品都乘以同一个 12，因此 carry 水平只有在月度周期上才是年化率，
#   且不同板块之间不可比较——这正是同时保留板块内和不分板块百分位数的原因。若要使水平可比，需要每个合约自己的到期日，而连续合约面板没有该信息。
# - 展期周标记只是日历近似，并非合约自己的到期日。季度周期的产品不会每月展期，但该标记仍为所有产品标出每个月的最后一周。
# - 曲率需要第三个期限，因此面板只包含两个期限时该值为 null。
# - 此处的每个特征都是预先写定的规则。`04_model_based_features` 会增加由模型输出构成的特征，其规则由数据估计。
