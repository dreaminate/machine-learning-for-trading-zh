# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     kernelspec:
#       display_name: Python 3 (ipykernel)
#       language: python
#       name: python3
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
# ---

# %% [markdown]
# <a id="sp-500-equity--option-analytics-feature-engineering"></a>
#
# # 标普 500 股票与期权分析：特征工程
#
# 本书多数特征矩阵由一个市场的历史数据构成；本案例则由两个市场的数据构成。每个交易时段，一只股票上市的期权会按不同的行权价和到期日报价；任一合约的**隐含波动率**，是能够解释其实际成交价格的波动率。按行权价和到期日汇总后，形成该股票的**隐含波动率曲面**：它反映期权市场今天为未来数周预期的价格变动幅度收取多少权利金。股价则反映股票市场今天为同一家公司支付多少。本案例检验的主张是，两个市场之间的分歧可以将股票彼此排序。
#
# 两个数据源在不同时间才变得可知，因此每个数据源*何时*可读取，与从中计算什么同样重要。本 notebook 构建各特征族，为每一族统一记录其延迟，检验屏蔽较晚日期后所有共同取值都保持不变，并写出第 04 和第 05 阶段读取的矩阵。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 将隐含波动率水平转换为 z 分数和相对于各股票自身近期历史的百分位：公用事业股的隐含波动率可能为 20%，半导体股为 50%，两者水平不可直接比较；而这两种变换可用于跨股票比较
# - 将每个期权衍生列滞后一时段，使当日期权报价到可读取时再使用；股价列不滞后，并从一个声明值读取该延迟，而非维护一份需持续更新的列清单
# - 当输入只在部分交易时段有报价时，先将稀疏输入放到证券自身的交易时段日历上，再读取并按交易时段计算延迟和窗口
# - 屏蔽较晚日期后重建矩阵，并逐值比较两个版本共有的行；这样即使无人事先指出某项变换曾在全样本上拟合，也能将其发现
# - 建模前先阅读特征矩阵：各列的数值尺度、股票间在某日的分歧程度、多个列中有多少其实重复同一排序，以及数值能持续多久
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中参考、前置条件与产物
#
# 第 8 章第 8.1–8.6 节。通过 `load_sp500_daily_bars()` 和 `load_sp500_options_surface()` 读取每日股票 bar 和每日期权曲面汇总；[`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 已确定这两个加载器的覆盖范围。`config/setup.yaml` 声明特征登记表、每个窗口、参与排序的列和留出集边界。本 notebook 写出 `features/financial.parquet` 及其 `.digest.json` sidecar，由 [`04_model_based_features`](04_model_based_features.ipynb) 读取并在这些列旁增加拟合得到的条件波动率，也由 [`05_evaluation`](05_evaluation.ipynb) 读取并逐折检验这些特征是否具有预测能力。此处不筛选预测内容：该工作由 `05_evaluation` 负责，并按折执行。

# %%
"""标普 500 股票与期权分析：特征工程。"""

from datetime import date

import numpy as np
import polars as pl
import yaml

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.coverage import absent_calendar_sessions
from case_studies.utils.feature_engineering import (
    assert_values_agree,
    assign_families,
    contiguous_run,
    families_from_config,
    family_coverage,
    plot_coverage_through_time,
    plot_cross_sectional_dispersion,
    plot_feature_distributions,
    plot_persistence,
    plot_redundancy_clusters,
    plot_timing_contract,
    register_frame,
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_surface
from utils.paths import display_path, get_case_study_dir

apply_notebook_warning_policy()

CASE_STUDY_ID = "sp500_equity_option_analytics"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
FEATURES_DIR = CASE_DIR / "features"

# %% [markdown]
# 下方会读取并用两个参数限定样本。股票 bar 和期权曲面都是覆盖这五年的授权数据摘录，因此默认参数覆盖全部数据。裁掉任一端都会缩短运行时间，但也会缩短 C 节滚动窗口可用的历史；而且每个横截面排序都是在每个日期对当日有报价的股票计算，所以缩短窗口会得到不同的量，而非同一量的较小样本。

# %% tags=["parameters"]
START_DATE = "2017-01-01"
END_DATE = "2021-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 特征登记表、每个窗口、参与排序的列映射、合约选择规则和留出集边界，都在 `config/setup.yaml` 中声明并在此绑定。若在单元格中重新输入窗口，就会为登记表、预热断言和时序图共同依赖的设置创建第二个事实来源；任一处修改后，两份设置就会不一致。
#
# 下方打印每项设置所作出的决策，而非只打印其数值。各窗口本身会与使用它的特征族并列展示。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FEATURES = setup["features"]
FAMILIES = families_from_config(setup)
W = FEATURES["windows"]
RANKED = FEATURES["ranked"]
SURFACE = FEATURES["surface"]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
IV_LAG = int(setup["decision"]["iv_feature_lag"].split("_")[0])
DECISION_CYCLE = int(setup["labels"]["horizons"][setup["labels"]["primary"]].rstrip("Dd"))

# 面板键、每个回看窗口所限定的实体，以及每个横截面统计所使用的分组键。
PANEL_KEY = ["symbol", "timestamp"]
SECURITY = "sec_id"
# 每个回看窗口都在单个证券的一段连续交易时段内计算。
SERIES = [SECURITY, "_run"]
WITHIN_DATE = "timestamp"

print(
    f"{len(FAMILIES)} feature families are declared, each with the history it reads and the "
    "delay it waits."
)
print(
    f"An option-derived column is read {IV_LAG} session after the close it summarizes; a "
    "share-price column is read at that close."
)
print(
    f"A missing option quote is carried forward across at most {W['iv_forward_fill']} trading "
    "sessions before the column is left empty."
)
print(
    f"Risk-adjusted momentum divides by an annualized volatility floored at "
    f"{W['risk_adjusted_vol_floor']:.0%}, so a share that barely moved over the quarter cannot "
    "take an unbounded ratio into the within-date ranking."
)
print(
    f"{len(RANKED)} columns are carried a second time as their standing among the names quoted "
    "that session."
)
print(
    f"The book rebalances every {DECISION_CYCLE} sessions, so a feature has to hold its ordering "
    f"for {DECISION_CYCLE} sessions to be tradable; that is what F6 looks for."
)
print(
    f"Everything from {HOLDOUT_START} onward is the holdout: no choice here reads it, and D.3 "
    "rebuilds the matrix without it to prove that."
)
print(
    f"Option contracts are selected by days to expiry {SURFACE['dte_buckets']} and by delta "
    f"{SURFACE['delta_targets']}, upstream of this notebook."
)

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 假设认为哪些信息应当具有预测能力
#
# 这一假设是横截面的，讨论两个市场之间的分歧。期权市场为某家公司未来一个月的结果分布定价；股价则反映股票市场今天为它支付多少。主张是，可以根据期权相对于股票随后表现是否定价偏高，对公司进行排序，而且该排序在接下来一周能够带来收益。
#
# 该假设依赖的特征族是**方差风险溢价（variance risk premium）**：隐含波动率与股票实际实现波动率之差，以波动率点数表示。这是此处唯一同时读取两个市场的数值；`config/setup.yaml` 将其列为因果阶段估计效应的处理变量。围绕它的其他特征族描述溢价来自何处：隐含波动率水平本身、水平如何变化，以及曲面在行权价和预测期维度上的形状。
#
# **条件变量**是实现波动率，它是状态变量而非信号：它描述排序必须在何种离散程度下获得收益，并不预期它本身能给公司排序。股票动量加入矩阵则是出于另一原因：它是期权衍生特征需要替代的信号，因此保留动量，后续比较才有意义。
#
# **计算框架**对每个横截面统计采用单个决策日期，对每个滚动统计采用单个证券。公用事业股与半导体股的隐含波动率水平不可直接比较，因此八列还会按各决策日的横截面转换为百分位。
#
# 特征登记表在 `config/setup.yaml` 中声明，每个特征族一行，并按**可观测性**划分：读取期权曲面的所有特征滞后一时段，读取股价的特征则不滞后，原因见 B 节。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "inputs", "lookback (bars)", "lag (bars)", "frame"]
)

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入与可观测性
#
# 每行对应一个证券和一个交易时段。两个数据表的到达时间不同，因此它们不能按同一时点读取。
#
# **股票 bar**提供的是原始报价，同时附有 `adj_factor`，即将价格调整到与该证券其他历史时期可比口径的累计因子。直接用原始收盘价计算收益并不正确：一拆四会看起来像亏损四分之三。将收盘价乘以该因子，才得到下方所有窗口所用的价格序列。收盘价在收盘时即已确定，因此截至交易时段 $t$ 的收盘价统计量在 $t$ 时已可知，不需滞后。
#
# 每个回看窗口都按**证券**界定，即使用 `sec_id`，而非股票代码。合并或分拆后股票代码可能重新分配，`adj_factor` 也会随新证券重新开始；若窗口跨过这次更替，就会拿一家公司的价格和另一家公司的价格比较。`02_labels` 会统计该数据摘录中的代码更替，并以同样方式构建标签，因此特征与其所评分的标签采用相同口径。
#
# **期权曲面汇总**将期权链压缩为每只股票每个交易时段一行，在每个固定到期期限分组内，选取最接近各 delta 目标的合约。按 delta 而非行权价选择，才能让行权价档位稀疏和密集的股票在同一列上具有相同含义。到期期限分组和目标值在 `config/setup.yaml` 中声明，并在上文打印；合约选择由本 notebook 上游的 `data/equities/market/sp500/materialize_options.py` 执行。
#
# **只有在股票期权有报价的交易时段，才会有曲面行；即使如此，数值仍可能缺失**。隐含波动率是通过*数值求解*得到的，而非直接报价：观测到期权价格后，数值求解出能够复现该价格的波动率。若买卖报价价差过宽，或合约离平值过远而无法确定波动率，求解就会失败；加载器会将失败结果转为空值，而非保留供应商的占位值。它也会将所有基于失败曲面点计算的指标置为空值，因此 30 日与 90 日期限之间的斜率在任一端缺失时都会缺失。下表展示处理后的结果，应首先查看覆盖率列。
#
# **曲面数值在其标注的交易时段内尚不可知**。日终隐含波动率要在收盘后才能求解并发布，因此在基于任何曲面数据进行计算前，所有曲面列都会先按 `setup.yaml::decision.iv_feature_lag` 声明的时段数移位。随后 C.1 节的动态特征直接基于滞后序列构建，而非事后才滞后，因此 z 分数不会将滞后水平与未滞后的历史混在一起。
#
# **滞后按交易时段计数，因此读取曲面前必须先重索引**。股票并非每个交易时段都有报价；若直接按曲面的行移位，就会回溯到该股票上次有报价的时点，让模型把两周前的水平误当成昨天的值。将曲面并入该证券实际交易的各时段后，缺失时段会显式成为空值；之后每个窗口——滞后、前向填充、动量、z 分数和滚动百分位——都按交易时段计数，含义也与登记表声明一致。前向填充最多延续 `features.windows.iv_forward_fill` 声明的交易时段数；这是对稀疏报价的明确容忍范围，并不表示该值仍是当前值。
#
# **证券自身的交易日历也有同样问题**。市场开市的某个交易时段，个别证券可能没有 bar，因此某行之前的一行不一定是前一个交易时段，按行数计算的 252 行窗口可能会回溯 253 个交易时段。`with_runs` 为面板交易时段编号，并在每个证券历史缺少交易时段处切分连续区间；下方所有回看窗口都按 `SERIES`（证券及其连续时段区间）计算：若窗口跨过缺失时段就不产生值，跨过缺口后还要重新预热。交易时段列表取自该面板的日期，因此下方单元格会先检查窗口内是否包含交易所的每个交易时段。
#
# **读取任一数据表前，先按 `setup.yaml::universe` 声明的边界限定投资范围。**`eligibility_rule` 为 `sp500_with_options`，满足条件的标准是股票带有期权曲面，因为策略从曲面读取排序信号。股票 bar 摘录的范围更广，且加载器提供了 `symbols=` 参数，但此前没有调用方传入。C 节的保留/剔除步骤本来也会从矩阵中移除多出的股票，因此在此限定不会改变输出值；它改变的是投资范围成为明确声明的边界，而非后续筛选的副产物。股票名单从曲面派生，不手工列出；随后逐个确认名单中的股票都有对应的股票 bar。
#
# 名单取自**整个**数据摘录，而非所请求的时间窗口，因为哪些股票有上市期权是数据集属性，而非一次运行的属性。名单数量会报告而不作断言：`n_assets` 描述生产数据摘录，而 CI 使用的缩减版摘录按设计只保留少量股票。
# `tests/test_eoa_universe_roster.py` 会在生产数据上核对该声明。

# %%
full_surface = load_sp500_options_surface()
full_bars = load_sp500_daily_bars()
ROSTER = sorted(full_surface["symbol"].unique().to_list())
assert ROSTER, "the option-surface extract carries no names to rank"
priced = set(full_bars["symbol"].unique().to_list())
assert not set(ROSTER) - priced, f"no share bars for {sorted(set(ROSTER) - priced)}"
outside = sorted(priced - set(ROSTER))

window = pl.col("timestamp").is_between(
    pl.lit(START_DATE).str.to_date(), pl.lit(END_DATE).str.to_date()
)
surface_raw = full_surface.filter(window)
SURFACE_COLS = [c for c in surface_raw.columns if c not in PANEL_KEY]

daily = (
    full_bars.filter(window & pl.col("symbol").is_in(ROSTER))
    .with_columns((pl.col("close") * pl.col("adj_factor")).alias("adj_close"))
    .sort([SECURITY, "timestamp"])
)

print(f"{daily.height:,} name-sessions of share bars, {daily['symbol'].n_unique()} tickers")
print(f"{daily[SECURITY].n_unique()} securities behind those tickers")
print(f"{surface_raw.height:,} surface rows carrying {len(SURFACE_COLS)} columns")
print(f"{daily['timestamp'].min()} to {daily['timestamp'].max()}")
DECLARED = setup["universe"]["n_assets"]
print(
    f"Universe {len(ROSTER)} names with an option surface"
    + ("" if len(ROSTER) == DECLARED else f" (a reduced extract; n_assets declares {DECLARED})")
    + f"; {len(outside)} priced names carry none and are excluded ({', '.join(outside)})"
)

# %%
SURFACE_DESCRIPTIONS = {
    "iv_30_atm": "at-the-money implied volatility, 30-day maturity, call and put averaged",
    "iv_7_atm": "at-the-money implied volatility, 7-day maturity",
    "iv_90_atm": "at-the-money implied volatility, 90-day maturity",
    "iv_30_put_25d": "25-delta put implied volatility, 30-day maturity",
    "iv_30_call_25d": "25-delta call implied volatility, 30-day maturity",
    "skew_rr_30_25d": "risk reversal: the 25-delta put less the 25-delta call",
    "skew_to_atm_ratio": "that risk reversal divided by the at-the-money level",
    "term_slope_near_atm": "the 30-day at-the-money level less the 7-day",
    "term_slope_far_atm": "the 90-day at-the-money level less the 30-day",
    "term_ratio_atm": "the 90-day at-the-money level over the 7-day",
    "term_convexity": "the 7-day and 90-day levels averaged, less the 30-day",
    "spread_atm_30": "bid-ask spread of the selected 30-day at-the-money call, over its mid",
    "qc_converged_share": "share of the two 30-day at-the-money legs whose solve converged",
}
# Polars 默认只显示较长数据框中的十行，其余行会省略。这是本 notebook 展示的最长表格，要求读者查看全部内容，因此必须完整显示。
pl.Config.set_tbl_rows(max(len(SURFACE_COLS), 12))

pl.DataFrame(
    {
        "column": SURFACE_COLS,
        "what it is": [
            SURFACE_DESCRIPTIONS.get(c, "see data/equities/market/sp500/materialize_options.py")
            for c in SURFACE_COLS
        ],
        "coverage": [1 - surface_raw[c].null_count() / surface_raw.height for c in SURFACE_COLS],
        "median": [surface_raw[c].median() for c in SURFACE_COLS],
    }
).sort("coverage", descending=True)

# %% [markdown]
# 随期限离 30 日期限越远，覆盖率越低：中盘股的 90 日期权报价往往过于稀疏，以至于无法定价。只要两个期限中任一项缺失，基于两者计算的指标就会缺失，因此跨越曲面范围最广的列在表格中的覆盖率最低。下游不会修复 C.1 节短暂前向填充之外的缺失；依赖这些列的特征族会继承该缺口，F1 节会逐个特征族展示这一点。


# %%
def with_runs(bars: pl.DataFrame) -> pl.DataFrame:
    """为面板交易时段编号，并标记每个证券内部连续的交易时段区间。"""
    sessions = (
        bars.select("timestamp")
        .unique()
        .sort("timestamp")
        .with_row_index("_session")
        .with_columns(pl.col("_session").cast(pl.Int64))
    )
    return (
        bars.join(sessions, on="timestamp")
        .with_columns(contiguous_run("_session", SECURITY).alias("_run"))
        .sort([SECURITY, "timestamp"])
    )


def on_session_grid(bars: pl.DataFrame, surface: pl.DataFrame) -> pl.DataFrame:
    """将期权曲面重索引到每个证券实际交易的时段。"""
    grid = bars.select(["symbol", *SERIES, "timestamp"])
    return grid.join(surface, on=PANEL_KEY, how="left").sort([SECURITY, "timestamp"])


def lag_surface(surface: pl.DataFrame) -> pl.DataFrame:
    """按声明的滞后时段移位所有曲面列，再对稀疏报价做有限前向填充。"""
    lagged = surface.with_columns(
        pl.col(c).shift(IV_LAG).over(SERIES).alias(c) for c in SURFACE_COLS
    )
    return lagged.with_columns(
        pl.col(c).forward_fill(limit=W["iv_forward_fill"]).over(SERIES).alias(c)
        for c in SURFACE_COLS
    )


assert not absent_calendar_sessions(daily["timestamp"].unique().to_list(), calendar="NYSE"), (
    "the share bars miss an exchange session, so their dates cannot number the sessions"
)
_stretches = with_runs(daily).select(SERIES).n_unique()
print(
    f"{_stretches - daily[SECURITY].n_unique()} skipped sessions split a security's history; "
    f"the windows run over {_stretches:,} unbroken stretches of {daily[SECURITY].n_unique()} "
    "securities"
)


# %% [markdown]
# <a id="c-feature-construction-one-subsection-per-family"></a>
#
# ## C. 特征构造：每个小节对应一个特征族
#
# <a id="c1-implied-volatility-level-dynamics-skew-and-term-structure"></a>
#
# ### C.1 隐含波动率水平、动态、偏度与期限结构
#
# 水平列直接来自曲面汇总，无需再构造。此处构造的是该水平相对于自身近期历史的位置，因为仅看水平值无法跨股票比较：包括逐时段变化、两个动量窗口上的变化、滚动 z 分数，以及该水平在自身滚动区间中的位置。最后一项是期权市场自己的惯例，有时称为隐含波动率历史排名：0 表示该窗口内最低水平，1 表示最高水平。所有这些都是单个证券自身序列上的滚动统计量，每个窗口均来自 `features.windows`。
#
# 滞后与前向填充已在上文应用，然后才读取水平值，因此 z 分数不会把滞后值与未滞后的历史混在一起。前向填充覆盖两类缺口：某时段该股票期权完全没有报价；或有报价但波动率求解失败。对特征而言，两者同样意味着数值缺失，因此以相同方式处理。由于输入面板使用证券自身的交易日历，填充上限按交易时段计，所以填充值最多滞后该数量的交易时段，而非该数量的报价记录。
#
# z 分数的分母是滚动标准差；对于隐含波动率几乎不变的股票，该值会趋近于零。为避免近似常量的序列产生无界数值，分母设有下限；该下限是固定常数，而非根据样本拟合得到的量。

# %%
ZERO_FLOOR = 0.001


def _zscore(column: str, window: int) -> pl.Expr:
    """在单个证券的一段连续交易时段内，计算 *column* 在 *window* 个时段上的滚动 z 分数。"""
    mean = pl.col(column).rolling_mean(window).over(SERIES)
    std = pl.col(column).rolling_std(window).over(SERIES).clip(lower_bound=ZERO_FLOOR)
    return (pl.col(column) - mean) / std


def surface_dynamics(surface: pl.DataFrame) -> pl.DataFrame:
    """计算滞后曲面的变化量、动量、z 分数和滚动百分位。"""
    pct_window = W["iv_percentile"]
    low = pl.col("iv_30_atm").rolling_min(pct_window).over(SERIES)
    high = pl.col("iv_30_atm").rolling_max(pct_window).over(SERIES)
    return surface.with_columns(
        *[
            (pl.col(c) - pl.col(c).shift(1).over(SERIES)).alias(f"d_{c}")
            for c in ("iv_30_atm", "skew_rr_30_25d", "term_ratio_atm")
        ],
        *[
            (pl.col("iv_30_atm") - pl.col("iv_30_atm").shift(w).over(SERIES)).alias(f"iv_mom_{w}d")
            for w in W["iv_momentum"]
        ],
        *[_zscore("iv_30_atm", w).alias(f"iv_30_atm_z_{w}") for w in W["iv_zscore"]],
        _zscore("skew_rr_30_25d", W["skew_zscore"]).alias(f"skew_rr_z_{W['skew_zscore']}"),
        _zscore("term_ratio_atm", W["term_zscore"]).alias(f"term_ratio_z_{W['term_zscore']}"),
        ((pl.col("iv_30_atm") - low) / (high - low).clip(lower_bound=ZERO_FLOOR)).alias(
            f"iv_30_atm_pct_{pct_window}"
        ),
    )


# %% [markdown]
# <a id="c2-realized-volatility"></a>
#
# ### C.2 实现波动率
#
# 股票实际发生了什么：用四种彼此不同、各有保留价值的估计方法衡量，并按 B 节所述在单个证券内部计算。
#
# **收盘到收盘**标准差是最简单的估计量，使用复权收盘价计算两个窗口。它每个交易时段只读取一个价格，丢弃 bar 中的其他价格，因此需要较长窗口才能稳定；按定义，它涵盖相邻两个收盘价之间的变动。
#
# **Garman-Klass** 每个交易时段读取四个价格而非一个——最高价对最低价，收盘价对开盘价——因此能提取更多当日信息，并在短得多的窗口内稳定。它看不到的恰好是收盘到收盘法涵盖的部分：其中每一项都是同一交易时段内的价格比，因此看不到隔夜变动。也正因为这些比率都在时段内计算，所以使用打印的原始价格而非复权价格：每个时段的调整因子是同一个数，在两个比率中会相消，先调整价格不会改变结果。若某个 bar 的开盘价和收盘价相差较大而区间较窄，单时段项可能为负，因此先将均值下限设为零，再开平方，而非开平方后才截断。
#
# **波动率的波动**衡量的是短窗口收盘到收盘估计量本身的离散程度。**非对称性**列等于收益立方的均值除以这些收益所对应的滚动离散程度，用来说明离散程度是否来自单一方向的变动。它与教科书中的样本偏度有两处刻意区别：每个收益都用该收益之前的滚动离散程度标准化，而非使用整窗估计出的单一数值，因此每项在其适用时点都可计算；此外，收益不先去均值，因为用 20 个观测估计日均值大多是噪声，在该预测期内减去它增加的误差大于消除的偏差。当窗口内波动率平稳且平均收益接近零时，两种方法结果相近，而日频股票序列通常正处于这种情形。

# %%
ANNUALIZE = setup["evaluation"]["periods_per_year"] ** 0.5
GK_COEFFICIENT = 2 * np.log(2) - 1


def realized_volatility(bars: pl.DataFrame) -> pl.DataFrame:
    """从股票 bar 计算收盘到收盘、区间型及高阶矩波动率。"""
    short, long_ = W["realized_vol"]
    gk_window, vv_window, skew_window = W["garman_klass"], W["vol_of_vol"], W["realized_skew"]
    df = bars.with_columns(
        pl.col("adj_close").pct_change().over(SERIES).alias("_ret")
    ).with_columns(
        (
            0.5 * (pl.col("high") / pl.col("low")).log().pow(2)
            - GK_COEFFICIENT * (pl.col("close") / pl.col("open")).log().pow(2)
        ).alias("_gk_session")
    )
    df = df.with_columns(
        *[
            (pl.col("_ret").rolling_std(w).over(SERIES) * ANNUALIZE).alias(f"rv_{w}")
            for w in (short, long_)
        ],
        (
            pl.col("_gk_session").rolling_mean(gk_window).over(SERIES).clip(lower_bound=0.0)
            * setup["evaluation"]["periods_per_year"]
        )
        .sqrt()
        .alias(f"gk_vol_{gk_window}"),
    )
    standardized = pl.col("_ret") / pl.col("_ret").rolling_std(skew_window).over(SERIES).clip(
        lower_bound=ZERO_FLOOR / 10
    )
    return df.with_columns(
        pl.col(f"rv_{short}").rolling_std(vv_window).over(SERIES).alias(f"vol_of_vol_{vv_window}"),
        standardized.pow(3)
        .rolling_mean(skew_window)
        .over(SERIES)
        .alias(f"realized_skew_{skew_window}"),
    ).select(
        [
            *PANEL_KEY,
            f"rv_{short}",
            f"rv_{long_}",
            f"gk_vol_{gk_window}",
            f"vol_of_vol_{vv_window}",
            f"realized_skew_{skew_window}",
        ]
    )


# %% [markdown]
# <a id="c3-equity-momentum"></a>
#
# ### C.3 股票动量
#
# 在单个证券内基于复权收盘价计算五种预测期的简单收益、跳月动量，以及经波动率缩放的对应形式。跳月动量用起始窗口与近期窗口的价格相除，而非相减两个区间收益，因为收益会复利累积，两个窗口收益之差并不等于中间区间的收益（Jegadeesh and Titman, 1993）。风险调整形式将中等预测期收益除以同一区间内实现的年化波动率，分母下限采用 `features.windows.risk_adjusted_vol_floor` 声明的值，以免变动极小的股票产生无界比率。

# %%
PRICE_FLOOR = 1e-8


def equity_momentum(bars: pl.DataFrame) -> pl.DataFrame:
    """计算多个预测期收益、跳月动量及其波动率缩放形式。"""
    ra_window = W["risk_adjusted"]
    df = bars.select([*PANEL_KEY, *SERIES, "adj_close"]).with_columns(
        pl.col("adj_close").pct_change().over(SERIES).alias("_ret")
    )
    df = df.with_columns(
        *[
            (
                pl.col("adj_close")
                / pl.col("adj_close").shift(w).over(SERIES).clip(lower_bound=PRICE_FLOOR)
                - 1
            ).alias(f"mom_{w}d")
            for w in W["momentum"]
        ],
        (
            pl.col("adj_close").shift(W["skip_recent"]).over(SERIES)
            / pl.col("adj_close").shift(W["skip_start"]).over(SERIES).clip(lower_bound=PRICE_FLOOR)
            - 1
        ).alias("mom_skip_recent"),
        (pl.col("_ret").rolling_std(ra_window).over(SERIES) * ANNUALIZE).alias("_rv_ra"),
    )
    return df.with_columns(
        (
            pl.col(f"mom_{ra_window}d")
            / pl.col("_rv_ra").clip(lower_bound=W["risk_adjusted_vol_floor"])
        ).alias(f"mom_risk_adj_{ra_window}")
    ).select(
        [
            *PANEL_KEY,
            *[f"mom_{w}d" for w in W["momentum"]],
            "mom_skip_recent",
            f"mom_risk_adj_{ra_window}",
        ]
    )


# %% [markdown]
# <a id="c4-the-variance-risk-premium"></a>
#
# ### C.4 方差风险溢价
#
# 这是该假设所指的量：期权市场对未来一个月定价的波动率，相对于股票过去一个月实际实现的波动率。它是两个同单位波动率之差，因此无需缩放；其滚动 z 分数表示今天的溢价对该股票而言是否异常，而非绝对值是否偏高。
#
# 这是唯一同时读取两个数据表的特征族，因此要在二者连接后构建，而非放在任一输入各自的小节中。
#
# <a id="c5-cross-sectional-position"></a>
#
# ### C.5 横截面位置
#
# 多空组合依据相对位置行动，因此 `features.ranked` 指定的八列还会转换为各股票在决策日横截面中的百分位。百分位只在该日期有报价的股票中计算，因为这就是决策所面对的横截面；不跨日期合并，否则会把横截面主张与时间序列主张混为一谈。


# %%
def variance_premium(df: pl.DataFrame) -> pl.DataFrame:
    """计算隐含波动率减去实现波动率，并衡量该差额对这只股票而言有多异常。"""
    short = W["realized_vol"][0]
    with_spread = df.with_columns(
        (pl.col("iv_30_atm") - pl.col(f"rv_{short}")).alias("ivrv_spread")
    )
    window = W["vrp_zscore"]
    return with_spread.sort([SECURITY, "timestamp"]).with_columns(
        _zscore("ivrv_spread", window).alias(f"vrp_z_{window}")
    )


def cross_sectional_position(df: pl.DataFrame) -> pl.DataFrame:
    """计算登记表中每个排序列在决策日横截面中的百分位。"""
    return df.with_columns(
        (
            pl.col(source).rank().over(WITHIN_DATE) / pl.col(source).count().over(WITHIN_DATE) * 100
        ).alias(name)
        for source, name in RANKED.items()
    )


# %% [markdown]
# 前五个小节组合成一个函数，因此 D.3 可以在较短面板上重新运行整个构造并作比较。期权曲面先重索引到交易时段网格并完成滞后，然后才读取；由股票价格构造的特征族也连接到该网格。因此，在某个交易时段股票期权没有报价，它仍保有动量和实现波动率。
#
# 只有在假设涉及的两个量都存在时才保留该行：未来一个月的隐含波动率，以及股票实际实现的波动率。任一缺失，该行就无法承载策略据以排序的溢价，围绕它构建的每个特征族也就会描述一个无法进入排序的公司。
#
# **保留或剔除步骤的执行时点有两方面影响**。它必须在所有滚动窗口计算之后执行，因为若只在保留行上计算窗口，计数的就会是剩余行而非交易时段，并会悄悄跨过已删除的部分。它也必须在所有按日期计算的百分位之前执行，因为若先计算百分位，某行会相对于矩阵并未保留的股票排序，模型读取到的排序就不是它实际能交易的排序。


# %%
KEEP_IF_PRESENT = ["iv_30_atm", f"rv_{W['realized_vol'][0]}"]


def assemble(bars: pl.DataFrame, surface: pl.DataFrame) -> pl.DataFrame:
    """在证券自身交易时段网格上计算所有滚动及同期特征族。"""
    bars = with_runs(bars)
    lagged = surface_dynamics(lag_surface(on_session_grid(bars, surface)))
    return (
        lagged.join(realized_volatility(bars), on=PANEL_KEY, how="left")
        .join(equity_momentum(bars), on=PANEL_KEY, how="left")
        .pipe(variance_premium)
        .drop("_run")
    )


def build_features(bars: pl.DataFrame, surface: pl.DataFrame) -> pl.DataFrame:
    """按依赖顺序，从两个输入面板构建完整矩阵。"""
    return (
        assemble(bars, surface)
        .drop_nulls(subset=KEEP_IF_PRESENT)
        .pipe(cross_sectional_position)
        .sort(PANEL_KEY)
    )


built = build_features(daily, surface_raw)
NOT_FEATURES = {*PANEL_KEY, SECURITY}
feature_cols = sorted(c for c in built.columns if c not in NOT_FEATURES)
assignment = assign_families(feature_cols, FAMILIES)
print(f"{built.height:,} rows carrying {len(feature_cols)} features in {len(FAMILIES)} families")

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时序约定
#
# <a id="d1-what-each-construction-reads"></a>
#
# ### D.1 每种构造读取什么
#
# 上述构造涉及四类操作。**移位**读取同一证券序列的前一行，曲面滞后即属此类。**滚动窗口**——包括每个 z 分数、每种实现波动率、每个滚动区间和每项收益——以当前行结束，并在该证券的一段连续交易时段内读取固定数量的较早行，因此行数就是交易时段数。**同期差值**——方差风险溢价——读取同一行中的两列。**横截面统计**——八个百分位——通过 `.over("timestamp")` 计算，因此只读取该日期有报价的所有股票，不读取之前或之后日期。
#
# 这四类操作都不是拟合：此处没有边界、缩放器或编码器在全样本上估计参数后再应用于每行。C 节的两个下限是固定常数，这是另一回事。D.2 检查窗口，D.3 则同时检查这四类操作。
#
# <a id="d2-warmup"></a>
#
# ### D.2 预热期
#
# 滚动窗口必须积累足够交易时段才能产生数值。审计会检查窗口长度，而非只作文字描述：若窗口尚未填满就出现数值，说明计算读取了不存在的行；这正是断言要捕获的失败。列值出现得更晚仍会通过，因此低估预热长度的声明可能空洞地通过；只有每项声明都是真正下限时，审计才有意义。
#
# **由另一列构建的特征必须越过两个窗口，因此预热期应为两者之和减去共享的一行**。这里有三列属于这种情况。方差风险溢价的 z 分数回看 63 个时段；它所用的实现波动率已需要 20 个时段。波动率的波动计算 20 时段实现波动率在 21 个时段内的离散程度。非对称性列则在 21 个时段上取平均，每个收益除以它之前 21 个时段的离散程度。对这三列中的任一列，若只声明外层窗口，审计就会让实际提前 20 个时段填充的列通过。
#
# 审计在组装后的面板上运行，而非在最终写出的矩阵上运行，因为 C 节的保留/剔除步骤会删除序列中间的行；在此之后计数会低估每列实际消耗的历史。一次审计覆盖矩阵的两部分，这也源于 B 节的处理：读取任何曲面数据前，先将曲面映射到证券实际交易的时段，因此曲面窗口和股票窗口都按同一单位计数。

# %%
warmup_audit(
    assemble(daily, surface_raw),
    {
        f"iv_30_atm_z_{W['iv_zscore'][1]}": W["iv_zscore"][1],
        f"iv_30_atm_pct_{W['iv_percentile']}": W["iv_percentile"],
        f"iv_mom_{W['iv_momentum'][1]}d": W["iv_momentum"][1],
        f"skew_rr_z_{W['skew_zscore']}": W["skew_zscore"],
        f"term_ratio_z_{W['term_zscore']}": W["term_zscore"],
        f"vrp_z_{W['vrp_zscore']}": W["vrp_zscore"] + W["realized_vol"][0] - 1,
        f"rv_{W['realized_vol'][1]}": W["realized_vol"][1],
        f"gk_vol_{W['garman_klass']}": W["garman_klass"],
        f"vol_of_vol_{W['vol_of_vol']}": W["realized_vol"][0] + W["vol_of_vol"] - 1,
        f"realized_skew_{W['realized_skew']}": 2 * W["realized_skew"] - 1,
        f"mom_{W['momentum'][-1]}d": W["momentum"][-1],
        "mom_skip_recent": W["skip_start"],
    },
    entity=SECURITY,
)

# %% [markdown]
# <a id="d3-withholding-the-holdout-changes-nothing"></a>
#
# ### D.3 屏蔽留出集不改变任何结果
#
# 滚动窗口统计、同期差值和日期内统计有一项值得直接核验的性质：仅使用留出集之前的输入重新计算后，两个版本共有行上的值应完全一致。若参数是在整列上拟合的，就不具备该性质，因为截断数据列会改变参数，也会改变参数所应用的每一行。比较两个版本能一次性检查所有输出列，不需要事先指出哪些变换会拟合。一个版本有值而另一个版本为空值，也计作差异。

# %%
before = pl.col("timestamp") < HOLDOUT_START
seal = assert_values_agree(
    built.filter(before),
    build_features(daily.filter(before), surface_raw.filter(before)),
    columns=feature_cols,
    keys=PANEL_KEY,
)
seal.filter(pl.col("column").is_in([f"iv_30_atm_z_{W['iv_zscore'][1]}", "iv_rank", "vrp_z_63"]))

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 矩阵组装与覆盖率
#
# 面板键是 `symbol` + `timestamp`。股票价格加载器提供的其他列都不会进入此数据框：C.2 和 C.3 分别从 bar 面板选出计算后的特征列，并且只连接这些列，因此价格、成交量和调整因子在连接时都被舍弃；模型不会同时收到同期收盘价和由同一价格序列计算出的标签。此处只删除一列：`sec_id`，即所有回看窗口据以计算的证券标识；因为下游阶段按股票代码和交易时段连接。下方断言会锁定这点，确保上游新增列不会悄悄进入矩阵。
#
# C 节声明的保留/剔除步骤是唯一会删除行的地方；除 C.1 节有界的前向填充外，不做其他填补，因此某特征族在某日数据稀少时会显示为缺失，而非虚构一个水平值。凡是窗口长度超过保留/剔除步骤所检查的两个窗口的特征，都会在预热边界之前保持空值；F1 展示的正是这一点。

# %%
features = built.select([*PANEL_KEY, *feature_cols]).sort(PANEL_KEY)
assert set(built.columns) - set(features.columns) == {SECURITY}, "unexpected column dropped"
assert features.select(PANEL_KEY).is_duplicated().sum() == 0, "duplicate panel key"

# %%
coverage = family_coverage(features, assignment, every="1mo")
WARMUP_END = features["timestamp"].unique().sort()[max(f.lookback for f in FAMILIES)]
dropped = daily.height - features.height
print(
    f"{len(feature_cols)} features, {features.height:,} rows, {features['symbol'].n_unique()} names"
)
print(f"{features['timestamp'].min()} to {features['timestamp'].max()}, warmup ends {WARMUP_END}")
print(
    f"{dropped:,} name-sessions dropped for a missing implied or realized volatility "
    f"({dropped / daily.height:.1%} of the sessions the shares traded)"
)
floor = coverage.filter(pl.col("timestamp") >= WARMUP_END)
print(
    f"thinnest family-month past warmup {min(floor[c].min() for c in set(assignment.values())):.3f}"
    f", in {min(set(assignment.values()), key=lambda f: floor[f].min())}"
)
register_frame(FAMILIES, feature_cols).select(["family", "columns", "role", "representation"])

# %% [markdown] tags=["results"]
# 矩阵包含 **45 个特征**，覆盖 **626 个名称**、共 **481,087 行**，时间范围为 **2017-02-01** 至 **2021-12-31**。仅保留隐含波动率与实现波动率同时存在的行后，剔除了 **151,515 个“名称-交易时段”**，占股票交易时段的 **24.0%**。这些时段中，股票要么在应用一时段滞后和五时段前向填充后仍没有可读取的隐含波动率，要么位于证券序列开头、承担实现波动率窗口的一个月预热成本。在 **2018-02-01** 的预热边界之后，任一月份覆盖率最低的特征族为偏度与期限结构，覆盖率 **0.570**：期限之间的指标要求两个期限在同一时段都有报价，因此若某股票的 90 日期权无法定价，该日期整个特征族都会缺失，而非仅少一列。

# %% [markdown]
# <a id="f1-coverage-through-time"></a>
#
# ### F1. 随时间变化的覆盖率
#
# 图中有两种现象，原因各不相同。标记边界之前，长窗口特征族按构造必然为空：回看一年的统计量必须在积累满一年历史后才可能出现，因此各特征族会随着自身最长窗口逐渐填满而上升，最后一个特征族在边界处趋于平稳。
#
# 边界之后仍存在的缺口需要仔细解读：没有可读取 30 日平值隐含波动率的行根本没有画在图中，因为覆盖率计算前，保留/剔除步骤已将其删除；因此图上每一行都有该水平值。两个由股价构造的特征族覆盖率为 1，原因相同：股票只有在实际交易时才会有对应行进入矩阵。
#
# 覆盖率低于 1 的部分来自每个特征族中的*其他*成员。特征族覆盖率是其各列覆盖率的平均值，因此只要除 30 日水平值之外的列有缺失，整个特征族的覆盖率就会下降：7 日和 90 日期限的求解覆盖远低于 30 日；较长滚动窗口则要等股票报价历史足够长才能填满。偏度和期限结构覆盖率最低，因为两种影响都作用于它们——两个期限之间的指标只要任一端缺失就会缺失。

# %%
plot_coverage_through_time(
    coverage,
    warmup_boundary=WARMUP_END,
    title="The option families stay thinner than the price families throughout",
    subtitle="Monthly share of rows carrying a value, per feature family",
    alt=(
        "Line chart of the share of rows carrying a value, by feature family, by month, on an "
        "axis running from about 0.27 to one. Equity momentum starts lowest at roughly 0.28 and "
        "climbs through 2017, stepping up to one at the marked warmup boundary at the start of "
        "2018. Realized volatility climbs from about 0.4 to one within the first two months and "
        "stays flat there. Surface quality and the cross-sectional ranks run just under one for "
        "the rest of the sample and the implied volatility level a little below them, between "
        "about 0.84 and 0.93. The implied volatility dynamics and the variance risk premium sit "
        "lower again, between roughly 0.68 and 0.82, and skew and term structure is lowest and "
        "the most ragged throughout, swinging between about 0.55 and 0.75. Every option-derived "
        "family is ragged month to month where the two price families are smooth."
    ),
)

# %% [markdown]
# <a id="f4-the-timing-contract"></a>
#
# ### F4. 时序约定
#
# 图中的条形对应登记表声明，每个特征族一条；特征族声明的是一个整体边界，而非逐列声明。八个特征族中有六个的边界等于其成员的最长回看范围。横截面排序族则不是：登记表为它声明了一年回看期和一时段延迟；但它所排序的八列中，最长回看期是 63 时段收益，另有三列来自股价且完全不延迟。该声明在回看范围和延迟两方面都偏保守，因此图条比特征族实际读取的范围更宽、时间更晚，不会造成泄漏。D.2 节按列进行审计，正是因为这一点；尽管如此，审计检查的是输出水平列，而非由它们转换出的百分位：百分位继承其来源列的预热期，因为空值来源会产生空值排序。
#
# 延迟是这项约定的另一半，但图中无法解析它：与最长一年的回看范围相比，一时段延迟太短，条形线难以显示，所以图上八个特征族中有六个看起来都触及决策线，实际只有两个如此。A 节打印的登记表才清楚列出了延迟。

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="trading sessions",
    title="Three families read a year of history and two read only today",
    subtitle="Register lookback per family; a gap at the right edge is a lag",
    alt=(
        "Horizontal bars, one per feature family, each extending leftward from the decision "
        "line at zero by that family's lookback. The cross-sectional ranks, the implied "
        "volatility dynamics and equity momentum run the full width of the axis to minus 252 "
        "sessions. Skew and term structure, the variance risk premium and realized volatility "
        "reach about minus 63. The implied volatility level and the surface quality family have "
        "a lookback of one session and are drawn as a sliver at the right edge, the second of "
        "them behind the legend. The one-session delay the register carries for the six "
        "option-derived families is too narrow to be visible at this scale."
    ),
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征概况
#
# 四项属性决定该矩阵是否可用：特征值的尺度、横截面是否有足够分歧以供排序、有多少列只是同一排序的不同名称，以及数值能持续多久。它们是否具有预测能力是 `05_evaluation` 要回答的问题，该阶段会逐折检验，而非在此对全样本作判断。
#
# <a id="f2-feature-distributions"></a>
#
# ### F2. 特征分布
#
# 隐含波动率特征族按读者判断所需的尺度展示：水平值、逐时段变化、两个 z 分数、水平值在自身滚动区间中的位置，以及它在当日有报价股票中的排序。同一个量以水平、z 分数和百分位表示时看起来完全不同，保留这三种形式正是为了比较这些差异。

# %%
plot_feature_distributions(
    features,
    [
        "iv_30_atm",
        "d_iv_30_atm",
        f"iv_30_atm_z_{W['iv_zscore'][0]}",
        f"iv_30_atm_z_{W['iv_zscore'][1]}",
        f"iv_30_atm_pct_{W['iv_percentile']}",
        "iv_rank",
    ],
    title="The cross-sectional rank is flat where the level it ranks is skewed",
    subtitle="Implied volatility family across all name-sessions, display tails clipped",
    alt=(
        "Six histograms in two rows. The level is a right-skewed hump peaking near 0.22 with a "
        "long upper tail reaching one. Its session-over-session change is a narrow spike at "
        "zero. The two z-scores are broad and themselves right-skewed, the 63-session one "
        "spanning about minus two to four and the 252-session one reaching six. The position "
        "within the trailing range is right-skewed across its zero-to-one span with a spike at "
        "each end, and the percentile among the names quoted that session is close to uniform "
        "across zero to a hundred."
    ),
)

# %% [markdown]
# <a id="f3-cross-sectional-dispersion-through-time"></a>
#
# ### F3. 随时间变化的横截面离散程度
#
# 横截面策略需要股票之间存在差异。若某日的带宽缩至零，就没有可供排序的差异，无论隐含波动率平均水平是多少。这里的带宽按每个交易时段内有报价的股票计算，只绘制这些日度带宽的月度汇总；因此它衡量的是某一时段股票之间相差多大——这也是排序模型接受评分时所依据的唯一离散程度。图中展示方差风险溢价，因为假设要按该量排序。

# %%
plot_cross_sectional_dispersion(
    features,
    "ivrv_spread",
    every="1mo",
    title="The spread between implied and realized never closes across names",
    subtitle="Interdecile band of implied minus realized volatility, by month",
    alt=(
        "Shaded band of the 10th to 90th percentile of implied minus realized volatility by "
        "month, with the median drawn through it. The median sits a little above zero for most "
        "of the sample and the band runs roughly minus 0.05 to plus 0.1. In the first quarter of "
        "2020 the median drops to about minus 0.32 and the lower edge of the band to about minus "
        "0.6 as realized volatility overtakes implied. Through the rest of 2020 the median "
        "recovers above zero and the band stays wider than before, narrowing again during 2021. "
        "The band is never a single line."
    ),
)

# %% [markdown]
# <a id="f5-redundancy-structure"></a>
#
# ### F5. 冗余结构
#
# 以距离 $1 - |\rho|$ 聚类，可以将承载相同排序的特征分到一组，无论符号如何。若两项特征位于截断线以上，它们足够相似，线性模型无法区分各自的贡献。此处报告聚类结果，不做进一步处理。`05_evaluation` 会在其逐折筛查旁报告同一截断线以上的特征对，**下游不会因此删除任何一对中的某个成员**：模型 notebook 会读取整个矩阵，相关特征列会一起进入估计器。聚类的用途是帮助读者判断拟合模型：若一个线性系数分摊到四个承载同一排序的特征列上，其数值大小对该排序的说明力就低于表面所示；基于树模型的重要性也会以相同方式分摊。

# %%
CUT = 0.7
clusters = plot_redundancy_clusters(
    features,
    feature_cols,
    cut=CUT,
    title="The surface points are one ordering under several names",
    subtitle=r"Average linkage on $1 - |\rho_s|$, cut drawn at $|\rho_s| = 0.7$",
    alt=(
        "Dendrogram of every feature in the matrix, distance running from one on the left to "
        "zero on the right with the cut drawn as a dashed vertical line. The tightest cluster is "
        "the three at-the-money implied volatility maturities with the two 25-delta wings, which "
        "join at almost zero distance. The two realized volatility windows and the Garman-Klass "
        "estimator form a second tight cluster, and the implied volatility and realized "
        "volatility ranks attach to that combined block. The variance risk premium, its z-score "
        "and its rank form a third. The 252-session z-score joins the position within the "
        "trailing range, and each momentum horizon sits with its own percentile. The term "
        "structure columns form their own block apart from the far slope, which sits among the "
        "implied volatility dynamics instead, and the skew columns form another block. The two "
        "surface quality columns branch off at the root, sharing an ordering with nothing else."
    ),
)

# %% [markdown]
# <a id="f6-persistence-and-rank-stability"></a>
#
# ### F6. 持续性与排序稳定性
#
# 右侧面板比较连续**再平衡**时点的排序；`config/setup.yaml` 将再平衡规定为星期五收盘。左图是特征而非收益的自相关，延伸至四个决策周期。若某特征的数值在下次再平衡前已经衰减，即使它在计算当日预测很好，也无法支持这一决策频率。自相关按每个证券分别在相隔一个滞后单位的日期对上估计，再对证券取中位数并给出证券间的 bootstrap 区间；因此它衡量单个名称能否维持自身数值，而非各名称之间是否处于不同水平。
#
# 基于 B 节所述原因，此处实体采用证券而非股票代码；因此图取自丢弃 `sec_id` 之前的面板，而非已输出的矩阵。否则，股票代码若转给新公司，这项测量就会把一家公司的数值与另一家公司比较，并将结果误报为持续性。

# %%
DECISION_DATES = (
    features.group_by(pl.col("timestamp").dt.truncate("1w"))
    .agg(pl.col("timestamp").max().alias("decision"))["decision"]
    .sort()
    .to_list()
)

plot_persistence(
    built,
    [
        "iv_30_atm",
        f"iv_30_atm_z_{W['iv_zscore'][0]}",
        "ivrv_spread",
        f"rv_{W['realized_vol'][0]}",
        f"mom_{W['momentum'][2]}d",
    ],
    entity=SECURITY,
    max_lag=4 * DECISION_CYCLE,
    decision_dates=DECISION_DATES,
    title="The premium's memory is gone in four rebalances; its inputs keep half",
    subtitle=f"Median over securities to {4 * DECISION_CYCLE} sessions",
    alt=(
        "Two panels. On the left, autocorrelation against lag in sessions: all five series start "
        "near one. The quarterly return decays slowest and is still near 0.57 at twenty "
        "sessions; the realized volatility and the implied volatility level are both near 0.46 "
        "there. The implied volatility z-score and the implied-minus-realized spread fall much "
        "faster and are close to zero by twenty sessions, the spread the lower of the two at the "
        "end. The bootstrap ribbon is narrow enough to be hard to see except around the implied "
        "volatility level. On the right, the cross-sectional rank correlation between "
        "consecutive weekly rebalances: the implied volatility level and the quarterly return "
        "are highest at about 0.9, the realized volatility just below them, the "
        "implied-minus-realized spread about 0.65 and the z-score lowest at about 0.55."
    ),
)

# %% [markdown] tags=["results"]
# 冗余树在 $|\rho_s| = 0.7$ 处截断后，留下 **24 个簇**，覆盖 **45 列**；因此，矩阵中近一半的列都重复了其他列已经承载的排序。

# %%
print(f"{len(set(clusters.values()))} clusters over {len(feature_cols)} features at cut {CUT}")

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 写出
#
# 矩阵写入 `features/financial.parquet`，并被读取两次。[`04_model_based_features`](04_model_based_features.ipynb) 从中读取隐含波动率水平，并减去其根据价格估计的条件波动率，以得到此处构建的溢价的第二种版本；它也会读取本 notebook 的溢价列进行比较。[`05_evaluation`](05_evaluation.ipynb) 读取整个矩阵，并逐折检验其中是否有任何特征具有预测能力。
#
# parquet 旁边会写一个较小的 JSON 文件，称为**摘要 sidecar**。它记录矩阵数值的哈希、行数、键列，以及构建矩阵所用每个面板的哈希。哈希针对内容而非文件字节计算，因此相同数值即使按不同的行顺序重新写入，哈希仍不变；任一数值变化都会改变哈希。这使后续阶段能够判断矩阵是否改变：若某阶段记录了训练时使用的矩阵，就可以识别矩阵此后是否发生变化，而文件名和修改时间做不到这一点。本阶段不读取上游案例研究产物，因此 sidecar 记录的是两个已加载的面板，且各自只保留实际使用的列和时间窗口。

# %%
record = write_artifact(
    features,
    FEATURES_DIR / "financial.parquet",
    keys=PANEL_KEY,
    written_by=f"case_studies/{CASE_STUDY_ID}/03_financial_features.py",
    inputs={
        "load_sp500_daily_bars": value_digest(
            daily.select([*PANEL_KEY, SECURITY, "open", "high", "low", "close", "adj_factor"])
        ),
        "load_sp500_options_surface": value_digest(surface_raw.select([*PANEL_KEY, *SURFACE_COLS])),
    },
)
print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')}, digest {record['digest']}")
print(f"Read by 04_model_based_features.py and 05_evaluation.py, on {PANEL_KEY}")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵包含什么，以及它应覆盖什么
#
# 以上各节描述构建了什么。本节转而说明实际产出了什么，并提出两个问题。
#
# 第一个是常规问题：每列包含什么——空值占多少、恰为零的值有多少、极端值距分布主体多远、该列是否为常量。超过某个阈值意味着需要作出解释，而非直接判定对错。收盘价有 45% 空值属于缺陷；计算两个到期日之间的指标时，45% 空值则可能是预期情况。收益有一半为零是缺陷；方向指示变量有一半为零则是正确的。只有结合列本身的含义才能判定，因此检查负责报告，本 notebook 负责签核。
#
# 第二个问题无法靠空值计数回答。**覆盖率以标签声明的键为参照，而非以矩阵当前包含的行为参照**。若应有一百万行而矩阵只输出一千行，矩阵即使没有空值也仍然错误；由于缺失行不存在，矩阵内部无法指出这一点。标签是正确的参照，因为某个带标签的 `(symbol, timestamp)` 若没有特征行，就无法交给任何模型评分；在任何特征族拟合前，它已从所有特征族中同时丢失。
#
#
# 相对于该参照出现缺口本身并不一定是缺陷，因此矩阵会在打印数量前声明哪些键允许缺失。缺失预算由两个机制决定，且上文已说明。`KEEP_IF_PRESENT` 只保留滞后 ATM 隐含波动率和滚动实现波动率都存在的键；因此，在 `realized_vol` 预热完成、且曲面报价已滞后 `IV_LAG` 个交易时段之前，证券不承担输出值的义务。此外，数据摘录中每只证券的首个期权报价晚于价格面板起点，所以每只证券的首个可用行都会相应后移同样的时间。下方预算由这些窗口和输入推导相加，而非手工填写。最终签核针对的是残差：证券自身历史跨度内的缺失键，以及缺失量超过预算机制的证券。

# %%
LEADING_BUDGET = W["realized_vol"][0] + IV_LAG
print(
    f"leading budget {LEADING_BUDGET} sessions = {W['realized_vol'][0]} of trailing realized "
    f"volatility + {IV_LAG} of surface lag"
)

report = quality_report(
    features,
    name="financial features",
    key_columns=PANEL_KEY,
    expected=label_universe(CASE_DIR, keys=PANEL_KEY),
    keys=PANEL_KEY,
    entity="symbol",
    session="timestamp",
    expected_missing={
        "leading": (LEADING_BUDGET, "trailing realized volatility, then the surface lag"),
        "interior": (None, f"the surface carries no usable lagged {KEEP_IF_PRESENT[0]}"),
    },
)
render_quality_report(report)

# %% [markdown]
# 四种情况中有两种由声明的机制解释；只有 notebook 验证声明确实成立，声明才有意义。下方两项检查以相同方式回答同一个问题：对于某种机制应解释的键，输入中是否原本有一行却被本阶段丢弃，还是输入从未包含这一行？检查按矩阵实际读取时应用的滞后进行——缺口当天的曲面行并不相关，特征所需的是前一个交易时段的行。

# %%
sessions = daily.select("timestamp").unique().sort("timestamp").with_row_index("i")
usable = surface_raw.filter(pl.col(KEEP_IF_PRESENT[0]).is_not_null()).select(PANEL_KEY).unique()


def carried_at_lag(keys: pl.DataFrame) -> int:
    """统计 ``keys`` 中有多少键在滞后一个交易时段的位置存在曲面输入。"""
    return (
        keys.join(sessions, on="timestamp")
        .with_columns((pl.col("i") - IV_LAG).alias("i"))
        .join(sessions, on="i", suffix="_src")
        .select("symbol", pl.col("timestamp_src").alias("timestamp"))
        .join(usable, on=PANEL_KEY, how="semi")
        .height
    )


classified = report["missing_classified"]
interior = classified.filter(pl.col("where") == "interior")
if interior.height:
    recoverable = carried_at_lag(interior.select(PANEL_KEY))
    print(
        f"interior: of {interior.height:,} holes the surface carries a usable "
        f"{KEEP_IF_PRESENT[0]} at the lag the matrix reads for {recoverable:,} "
        f"({recoverable / interior.height:.2%}); the rest have no source row to build from"
    )

over = (
    report["missing_per_entity"]
    .filter((pl.col("where") == "leading") & (pl.col("sessions") > LEADING_BUDGET))
    .with_columns((pl.col("sessions") - LEADING_BUDGET).alias("excess"))
)
if over.height:
    first_quote = usable.group_by("symbol").agg(pl.col("timestamp").min().alias("first_quote"))
    opens = (
        label_universe(CASE_DIR, keys=PANEL_KEY)
        .group_by("symbol")
        .agg(pl.col("timestamp").min().alias("panel_open"))
    )
    late = (
        over.join(first_quote, on="symbol", how="left")
        .join(opens, on="symbol", how="left")
        .filter(pl.col("first_quote").is_null() | (pl.col("first_quote") > pl.col("panel_open")))
    )
    print(
        f"leading: {over.height} securities spend more than the {LEADING_BUDGET}-session budget, "
        f"{int(over['excess'].sum()):,} sessions between them; the surface's first quote arrives "
        f"after the panel opens for {late.height} of them, which no window length covers"
    )

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 核对确认
#
# **覆盖率为 76.0%：五个标签声明的 629,444 个键中，矩阵覆盖 481,087 个。这正是需要提前声明预算的原因**。约四分之一的投资范围缺失，原因可能是数据摘录本身，也可能是缺陷，百分比无法判断是哪一种；分类结果可以。在 151,303 个缺失键中，有 136,472 个位于证券自身有报价的区间内，无法由任何窗口长度解释。上方检查再以唯一能判定原因的方式核查它们，并按矩阵实际读取的滞后时点，而非按该交易时段本身核查。**曲面在一个交易时段之前为 136,472 个内部缺失键中的 150 个提供了可用的 `iv_30_atm` 值**。其他所有内部缺失键都没有可用于构建特征的源数据行。
#
# 因此短缺来自授权数据摘录，而非本阶段：只要证券在某个时段交易过，就可以计算前向股价收益；而这里每一列都需要已成功求解的期权曲面报价，且股票的曲面报价时段远少于股价记录。若不在此说明，读者会在下游排行榜中遇到无法解释的缺口，也无法区分投资范围较窄与模型较弱；这些键在所有特征族拟合前就同时缺失，任何模型阶段都无法补回。
#
# **序列开头有 613 个证券恰好达到 21 个交易时段的预算，另有 314 个超过预算，超额合计 2,180 个交易时段**。预算由 20 个交易时段的实现波动率窗口加一个交易时段的曲面滞后构成；这 314 个证券中，有 312 个的首个曲面报价晚于其价格面板开始日期，任何窗口长度都无法覆盖这一段。**残差为 139 个键**：其中 16 个证券完全没有特征行，123 个位于各自历史末尾；占投资范围的 0.02%。
#
# **有 2,946 个键带有特征行但没有标签**，分布于整个样本的 588 个股票代码。这是相反的一类情况——曲面在某个交易时段有报价，而标签文件没有覆盖该时段；它们占矩阵的 0.6%，并且保留而不删除，因为没有标签的特征行不会参与后续连接。
#
# **`term_ratio_z_63` 在 96.2% 的行中为空值，情况比表面看起来更糟**。在输入 `term_ratio_atm` 有值的 207,526 行中，189,398 行仍没有 z 分数。原因在于窗口：63 时段标准化需要该列连续 63 个观测，而输入列本身有 56.9% 为空；稀疏序列上的滚动窗口几乎无法填满。保留该列是因为它一旦有值，就是模型阶段需要的标准化指标；但读者应知道它只代表每 26 行中的 1 行，并据此解读它获得的任何重要性。下方其他期限结构 z 分数也以较轻程度继承了同样的计算限制。
#
# **其余标记为空值的列都是期权衍生列，属于预期情况**。期限之间的指标需要两端都成功求解，因此 `term_ratio_atm`、`term_convexity` 和 `term_slope_far_atm` 的空值比例接近一半。`mom_252d` 和 `mom_skip_recent` 的空值比例为 21.1%，因为连续历史不足一年的股票无法填满 252 时段窗口。如何处理缺失值是建模选择，由模型阶段决定，而不是在此确定。
#
# **尾部**。四个重尾标记都落在*变化量*上：`d_iv_30_atm`、`d_skew_rr_30_25d`、`iv_mom_5d` 和 `iv_mom_21d`。隐含波动率的日度变化大多数时候接近零，偶尔会非常大，因此 99.9 百分位与 75 百分位之比在 30 至 95 之间属于这种分布的正常表现，并非需要缩尾处理的异常值。其旁边的横截面百分位列按构造有界，模型阶段正是按这些列排序。
#
# **没有任何列是常量，也没有列包含非有限值**。上方对两者都作了无条件检查，而五类特征中均未出现。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **写特征前先声明时序约定**。登记表在配置中固定各特征族的回看窗口和滞后；预热断言、时序图以及读者可运行的审查都会读取这些数值，而不是从代码中重新推导。
# - **移位前先把稀疏输入放到稠密日历上**。在面板自身的行上移位只会回退一*行*；只有面板每个交易时段都有一行时，才等于回退一个交易时段。先将曲面重索引到证券自身的交易时段，才能确保一时段滞后、前向填充上限及后续所有窗口都按交易时段计数。
# - **在决策所面对的范围内排序**。在决策日期内计算的百分位就是多空组合实际使用的排序；跨日期合并后再排名，虽然算式相同，却回答了另一个问题。
# - **通过构造检验封存约束，而非只作检查**。用截至边界的输入重建矩阵，再比较共同数值，可以捕获任何跨全样本拟合的变换，包括此前无人想到需要检查的变换。
# - **建模前先阅读矩阵**。分布、离散程度、冗余和衰减都会限制特征用途：横截面无离散度的特征无法排序；排序在再平衡周期内衰减的特征，也无法按该频率交易。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 前向填充会把缺失变成陈旧值，而非让它继续为空。它只向后延续，因此不会造成泄漏；但填充值与实际报价后保持不变的值无法区分，当前产物也不记录数值有多旧。两个曲面质量列无法补上这一信息：它们描述最近一次求解，而非数值的时间。
# - 波动率求解失败会留下缺口，前向填充只能部分弥合。因此期权衍生列的覆盖率始终低于价格列，而跨两个到期期限计算的指标覆盖率最低。基于该矩阵训练的模型会因特征不同而看到不同数量的行；缺失值如何处理是建模选择，本阶段不作决定。
# - Garman–Klass 完全在单个交易时段内计算，因此看不到任何隔夜变动；收盘到收盘收益包含隔夜变动，但每个时段只读取一个价格，需要较长窗口才能稳定。两者同时保留才能覆盖这两种信息，任何一种单独使用都不行。
# - 横截面百分位基于每个日期所有有报价的股票计算，而非经过流动性筛选的子集，因此报价稀疏的股票也会占据一个可能无法交易的排序位置。`setup.yaml` 声明了该筛选规则，后续阶段会应用。
#
# **下一步**：`04_model_based_features.py` 会增加由模型输出本身构成的特征，其规则从数据中估计，而非事先写定。
