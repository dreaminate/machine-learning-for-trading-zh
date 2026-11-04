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
# <a id="sp-500-options-label-engineering"></a>
#
# # 标普 500 期权：标签构建
#
# 标签是卖出跨式组合的收益——即同一只股票、相同执行价、相同到期日的一份看涨期权与一份看跌期权，并在同一时点卖出。期权头寸并非股票头寸：开仓时卖出的合约，平仓时必须是买回的同一合约；合约也会在卖出时确定的日期到期。本 notebook 将这一约定写成公式，检查每笔带标签的交易在开仓和平仓两端是否都有价格，衡量相互重叠的交易包含多少独立信息，测量特征工程前一个简单信号的收益，并写出模型阶段要训练的标签文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 通过在开仓和平仓时为同一份合约定价，构建期权头寸的前向收益，而不是平移价格列
# - 检查每笔带标签的交易在开仓和平仓两端是否都有报价，并按原因逐项核对没有标签的每一行
# - 按头寸结算日而非观察到信号的日期排除留出期，因为每份合约都有自己的结算日期
# - 衡量连续多日开仓、并同时持有数周的交易中，标签包含多少独立证据
# - 在特征工程之前，衡量一个简单信号相对于标签的收益，并用能处理重叠交易的标准误
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中参考、前置条件与制品
#
# 第 7 章第 7.2 节。通过 `load_sp500_options_straddles()` 和 `load_sp500_options_straddles_raw()` 读取每日共同执行价跨式组合面板及原始期权链；其覆盖范围由 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 确立。通过 `load_sp500_daily_bars()` 读取标的收盘价，并读取声明标签集合、交叉验证缓冲期和留出边界的 `config/setup.yaml`。
#
# 写入五个标签文件：`labels/ret_to_expiry.parquet`、`labels/fwd_ret_5d.parquet`、
# `labels/fwd_ret_10d.parquet`、`labels/fwd_ret_dh_5d.parquet` 和
# `labels/fwd_ret_dh_10d.parquet`；每个文件都有一个配套 JSON 文件，记录其构建来源。
# `04_model_based_features.py` 和 `05_evaluation.py` 读取主要标签；模型和回测阶段通过
# `utils/modeling.py` 和 `case_studies/utils/backtest_loaders.py` 加载该标签。`05_evaluation.py` 和 `90_ic_diagnostic.py`
# 读取 `fwd_ret_dh_10d`，`90_ic_diagnostic.py` 还读取 `fwd_ret_10d`。构建这些标签所依据的两个中间数据框
# `labels/contract_returns.parquet` 和 `labels/hedge_path.parquet` 由 `_label_artifacts.py` 生成；之所以需要该文件，是因为下文的往返计算并非简单平移。

# %%
"""标普 500 期权：标签构建。"""

from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.sp500_options._htm_backtest import SPLIT_GUARD_HIGH, SPLIT_GUARD_LOW
from case_studies.sp500_options._label_artifacts import accrued_hedge_pnl, ensure_label_artifacts
from case_studies.sp500_options._underlying_returns import reconcile_underlying_log_returns
from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_straddles
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

CASE_STUDY_ID = "sp500_options"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 有两个设置可以缩短运行时间，默认均未设置。`START_DATE` 将历史截断到更晚的起点；`MAX_SYMBOLS` 保留报价最多的指定数量股票。任一设置都能通过缩小面板来提速，但代价是影响两项按单个交易日横截面计算的统计量：E 节的离散度和 G 节的秩相关；两者都需要每个交易日有足够宽的横截面才有意义。

# %% tags=["parameters"]
MAX_SYMBOLS = 0
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签的所有内容都在 `config/setup.yaml` 中声明，并在此绑定。在单元格中填写的期限或边界，都是管线从该文件读取值的第二份副本；只要其中任一处被修改，两者就会出现偏差。
#
# 主要标签与四个诊断变体分别声明；它们的区别在用途，而不在构建方式：模型以 `ret_to_expiry` 训练，固定期限变体则用于展示同一笔交易若提前平仓、以及对冲掉方向敞口后，会获得什么收益。`labels.buffer` 是清洗间隔，即训练折与其后的验证折之间留出的历史区间，以确保验证开始时没有训练行的结果尚未确定。它与结果确定所需的期限分别声明，因为在此两者是不同的量；H 节会将二者一并列出。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = setup["labels"]["primary"]
VARIANT_LABELS = list(setup["labels"]["variant_buffers"])
LABEL_NAMES = [PRIMARY_LABEL, *VARIANT_LABELS]
HORIZONS = {
    name: int(resolve_label_horizon(CASE_STUDY_ID, name, setup).rstrip("Dd"))
    for name in VARIANT_LABELS
}
LABEL_BUFFER = setup["labels"]["buffer"]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
HOLDOUT_END = date.fromisoformat(setup["evaluation"]["holdout_end"])
RV_WINDOW = setup["features"]["windows"]["vrp_reference"]
SESSIONS_PER_YEAR = setup["evaluation"]["periods_per_year"]
INSTRUMENT_ID = "straddle_30d_atm"

# 每个标签在所有图表中使用同一种样式：主要标签采用突出色；每个固定期限标签系列采用各自颜色；系列中的 delta 对冲标签用虚线表示。
SHORT = min(HORIZONS.values(), default=0)
STYLES = {
    name: dict(
        color=COLORS["blue"]
        if name == PRIMARY_LABEL
        else COLORS["amber" if HORIZONS[name] == SHORT else "copper"],
        linestyle="--" if "_dh_" in name else "-",
        lw=2.2 if name == PRIMARY_LABEL else 1.4,
    )
    for name in LABEL_NAMES
}

print(
    f"Models train on {PRIMARY_LABEL}, the return on a straddle held until its contract "
    f"expires. Four diagnostic variants close the same trade after "
    f"{' or '.join(str(h) for h in sorted(set(HORIZONS.values())))} sessions instead, each "
    f"plain and delta-hedged; no model trains on them.\nEvery fold leaves {LABEL_BUFFER} of "
    f"history unused between its training and validation periods, which has to cover the "
    f"longest a trade stays open.\nSessions from {HOLDOUT_START} to {HOLDOUT_END} are the "
    f"holdout: the label files carry them and no diagnostic below reads them.\nThe baseline "
    f"signal in Section G reads implied volatility against {RV_WINDOW} sessions of realised "
    f"volatility, annualised over {SESSIONS_PER_YEAR} trading days."
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 期权价格隐含了市场对标的股票到期前会移动多远的看法。通过期权定价模型从价格中反推得到的这一看法，就是合约的*隐含波动率*：与报价权利金相一致的年化变动幅度。股票随后实际实现的波动率称为*已实现波动率*；本案例研究检验的假设是，前者平均高于后者，而且两者差距因标普 500 成分股而异。
#
# 卖出跨式组合就是收取这一差距的头寸。由于它在相同执行价持有一份看涨期权和一份看跌期权，股价向任一方向变动都会使一条腿受损、另一条腿获益；开仓时，头寸对方向几乎不敏感，主要暴露于变动幅度。执行价选择为*平值*——最接近股票当前交易价格的位置——此处对方向最不敏感。因此，标签是跨式组合在一段时间内的空头收益；它需要在不同股票之间排名，而非单独评判；使用标签的策略会卖出排名最高的股票。
#
# 决策频率来自 `setup.yaml`：观察一个交易时段的收盘价，并在下一交易时段收盘时开仓，标的是一份约一个月后到期的跨式组合。只有收盘价可用。AlgoSeek 期权链对每份合约每天记录一条收盘观测——`LastBidPrice`、`LastAskPrice`、`LastMidPrice` 及相应标的中间价——没有开盘价、最高价或最低价。因此，信号和成交都按收盘价报价，入场价取下一交易时段报价的中间价，即买方报价与卖方报价的中点。信号与成交相隔一个交易时段，而头寸会持有数周；C 节会衡量这一敞口窗口，并将入场时段本身排除在外。持有至到期决定主要标签的结果：头寸在到期日按标的内在价值现金结算。标签按每个交易时段采样，而不只在周五采样——这样可获得五倍行数，代价是交易重叠；F 节衡量这些样本的价值。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 标签构建前的准备
#
# **期权的前向收益必须在同一份合约上完成往返计算，而这正是该数据集容易诱发的错误。** 每日面板为每只股票、每个交易日记录一份 30 日平值跨式组合，但随着日历推进，该行背后的合约会改变：今天距到期日 30 天的合约，明天就只剩 29 天，因此明天的行对应不同执行价、且往往也对应不同到期日。若将面板中的价格列向前平移再做差，就会对两份不同合约的价格作差，并把更换合约的收益误当作盈利。标签需要的是*今天这份合约*在未来某日的价格，只有原始期权链包含该价格；因此 `_label_artifacts.py` 按 `(symbol, strike, expiration)` 查找每份持有中的合约，并返回入场权利金、各期限的退出权利金，以及持有期间每个交易日该合约自身的 delta。
#
# 标签不能跨越的实体边界就是该合约。入场发生在信号后的一个交易时段，因此整个窗口都严格位于承载该标签的行之后。标签在完整面板上构建；决定策略可交易哪些股票的流动性筛选放在下游执行，由 `setup.yaml:
# backtest.sweep.universe_filter` 声明。顺序很重要，因为前向偏移按行计数：若先筛选再偏移，计数的是剩余行而不是交易时段；某只股票若低于筛选门槛两周后又回来，窗口就会悄然跨过这段缺失期，而输出不会说明这一点。

# %%
ensure_label_artifacts(max_symbols=MAX_SYMBOLS, start_date=START_DATE)
contract_returns = pl.read_parquet(LABELS_DIR / "contract_returns.parquet")
hedge_path = pl.read_parquet(LABELS_DIR / "hedge_path.parquet")
straddles = load_sp500_options_straddles()
underlying = load_sp500_daily_bars()

# 记录在每个标签的 `inputs` 中：否则，使用更新后的下载数据重新运行时，将无法与本次运行区分。
CONTRACT_DIGEST = value_digest(contract_returns)
HEDGE_DIGEST = value_digest(hedge_path)
MARKET_DATA_DIGEST = value_digest(underlying, ["symbol", "timestamp", "close"])

signals = contract_returns["feature_date"]
per_session = signals.value_counts()["count"]
print(
    f"{contract_returns.height:,} round trips on {contract_returns['symbol'].n_unique()} names, "
    f"signalled {signals.min()} to {signals.max()}; {per_session.median():,.0f} names on the "
    f"median session, {per_session.min():,} on the thinnest and {per_session.max():,} on the "
    f"widest\nDigests - contract_returns {CONTRACT_DIGEST}, hedge_path {HEDGE_DIGEST}, "
    f"market_data {MARKET_DATA_DIGEST}"
)

# %% [markdown]
# 下文所有期限均按市场交易时段计算；这里仅依据源面板建立一次交易日历，而不是依据最终保留用于标签的行。断言保证这确实是市场日历，而不只是本面板的日历：在整个样本期间，跨式组合面板报价的交易时段与标的股票交易的交易时段完全一致，双方均无缺失。标签保留下来的行之间的相对位置是另一个量：这里某只股票大约只在一半交易时段有报价，因此按这些行计数时，缺口两侧的两行会被视为相邻；实际并无重叠的窗口也会因此看起来重叠。

# %%
calendar = straddles.select("timestamp").unique().sort("timestamp").with_row_index("_bar")
N_SESSIONS = calendar.height
span = pl.col("timestamp").is_between(calendar["timestamp"].min(), calendar["timestamp"].max())
assert sorted(underlying.filter(span)["timestamp"].unique()) == calendar["timestamp"].to_list()

# 入场在信号后的一个交易时段，因此期限为 h 的交易在 h+1 个交易时段后平仓。
calendar = calendar.with_columns(
    (N_SESSIONS - 1 - pl.col("_bar")).alias("from_end"),
    *(
        pl.col("timestamp").shift(-horizon - 1).alias(f"_end_{horizon}d")
        for horizon in set(HORIZONS.values())
    ),
)

panel = contract_returns.rename({"feature_date": "timestamp"}).join(
    calendar, on="timestamp", how="left"
)
print(f"{N_SESSIONS:,} panel sessions; {panel['timestamp'].n_unique():,} carry a signal")

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构建
#
# 下文统一采用一种执行惯例。跨式组合在 $t{+}1$ 时点按权利金
# $P_{t+1} = C_{t+1} + Q_{t+1}$ 卖出，并在 $h$ 个交易时段后以 $P_{t+1+h}$ 买回；两次价格均取自*同一份*合约的中间价，其收益为
#
# $$r^{(h)}_{i,t} = \frac{P_{i,t+1} - P_{i,t+1+h}}{P_{i,t+1}}$$
#
# 对合约 $i$ 而言，符号约定始终采用卖方视角：正值表示空头跨式组合获利。分母是收取的权利金，因此标签已经是相对于交易风险资本的收益，无需再缩放。
#
# delta 对冲变体会扣除该盈亏中的方向性部分。跨式组合只有在开仓时才对方向不敏感；股价偏离执行价后，两条腿不再相互抵消，剩下的是头寸的 *delta* $\Delta_d$——即标的股价每变动 1 美元，头寸价值相应变化的金额。用 $\Delta_d$ 股标的股票与该头寸对冲即可抵消这部分敞口；由于 delta 每天变化，对冲会沿该合约实际经历的路径在每个收盘时点重置：
#
# $$r^{(h),\text{dh}}_{i,t} = r^{(h)}_{i,t}
#   + \frac{1}{P_{i,t+1}}\sum_{d=1}^{h} \Delta_{i,d-1}\,(S_{i,d} - S_{i,d-1})$$
#
# 这里使用持有合约自身的 delta，而非面板的恒定期限 delta；后者每天都会在不同合约之间跳变，若用它对冲，就相当于对一个无人持有的头寸进行对冲。`accrued_hedge_pnl` 除累计盈亏外，还返回有报价的天数，因为存在缺口的路径求和只构成部分对冲：据此构建的标签并非公式所定义的量，D 节会将其置为 null，而不会把它呈现为完整对冲后的结果。
#
# 主要标签完全替换退出腿。持有至到期时，跨式组合按其内在价值以现金结算，根本不需要平仓交易：
#
# $$r^{\text{exp}}_{i,t} = \frac{P_{i,t+1} - |S_{i,T} - K_i|}{P_{i,t+1}}$$
#
# 其中，$K_i$ 是执行价，$T$ 是到期日，$S_{i,T}$ 是标的在该日的收盘价。结算使用未调整的历史收盘价，因为挂牌执行价与到期时的现货价格采用同一时点的价格基准；若只调整其中一个，就会使二者处于不同尺度。只有在开仓与到期之间没有公司行动时，该基准才保持一致；下方会检查这一点，并在不满足时将标签置为 null。
#
# **三种约定都以入场价格为分母，而不是对价格序列做差，因此都不是移位操作；`fixed_time_horizon_labels` 无法表达其中任何一种。** 因此，往返计算由 `_label_artifacts.py` 构建，并在此处读取。

# %%
panel = panel.join(accrued_hedge_pnl(hedge_path), on=["timestamp", "symbol"], how="left")

# %% [markdown]
# 随后，每个标签都由往返数据框中的一个表达式构成，并附上其结果完全可观测的日期。固定期限交易使用平仓日；主要标签使用到期日，该日期在开仓时就写入合约，且因交易而异。D 节会依据日历检查两者；决定 E 至 G 节允许读取什么数据的，是这个日期而非信号日。

# %% [markdown]
# 用到期日收盘价结算执行价，假设二者采用同一价格基准；开仓到到期之间发生公司行动会破坏这一假设：挂牌执行价仍保持合约最初写定的数值，而标的价格会被重述。因此，四比一拆股后若仍用 $200 执行价对照 $50 股价，就会记出数倍于权利金的亏损，这种结果不可能由交易者实际承受。现实中的合约会作调整，而本面板不包含调整后的条款，因此此处无法得知真实结果，标签应为 null，而不是错误数值。
#
# 若数据供应商自己的 `adjustment_factor` 超出区间，或
# 未调整收盘价相对前一交易时段的变动也超出区间；后一种检查能捕捉
# 供应商未标记的价格重述，但代价是，少数标的在单个交易时段确实发生如此大幅变动的合约也会被置为 null。`SPLIT_GUARD_LOW/HIGH` 从 `_htm_backtest` 导入，
# 而非在此重新声明，因为回测阶段稍后会针对同一问题应用相同检查；若复制阈值，两份数值会逐渐偏离。
#
# 面板中有 67 个交易时段被判定为机制变化；354,473 份合约中有 731 份在开仓与到期之间遇到这种变化。它们的 `ret_to_expiry` 中位数为 -5.59，而全体合约为 +0.19；亏损超过权利金十倍的 244 份合约中，有 139 份属于该组。

# %%
settlement = underlying.select(
    "symbol",
    pl.col("timestamp").alias("expiration"),
    pl.col("close").alias("_close_at_expiry"),
)
regime = (
    underlying.sort(["symbol", "timestamp"])
    .with_columns(
        (
            (
                ~(pl.col("close") / pl.col("close").shift(1).over("symbol")).is_between(
                    SPLIT_GUARD_LOW, SPLIT_GUARD_HIGH
                )
            ).fill_null(False)
            | (
                ~pl.col("adjustment_factor").is_between(SPLIT_GUARD_LOW, SPLIT_GUARD_HIGH)
            ).fill_null(False)
        )
        .cast(pl.Int32)
        .alias("_is_regime_change")
    )
    .with_columns(pl.col("_is_regime_change").cum_sum().over("symbol").alias("_regime_id"))
    .select("symbol", "timestamp", "_regime_id")
)
panel = (
    panel.join(settlement, on=["symbol", "expiration"], how="left")
    .join(
        regime.rename({"_regime_id": "_regime_at_entry"}),
        on=["symbol", "timestamp"],
        how="left",
    )
    .join(
        regime.rename({"timestamp": "expiration", "_regime_id": "_regime_at_expiry"}),
        on=["symbol", "expiration"],
        how="left",
    )
    .with_columns(
        pl.when(pl.col("_regime_at_expiry") > pl.col("_regime_at_entry"))
        .then(None)
        .otherwise(
            (pl.col("entry_straddle_mid") - (pl.col("_close_at_expiry") - pl.col("strike")).abs())
            / pl.col("entry_straddle_mid")
        )
        .alias(PRIMARY_LABEL),
        (pl.col("expiration") - pl.col("timestamp"))
        .dt.total_days()
        .cast(pl.Int32)
        .alias("dte_calendar"),
    )
)
for name, horizon in HORIZONS.items():
    exit_mid = pl.col(f"exit_straddle_mid_{horizon}d")
    ret = (pl.col("entry_straddle_mid") - exit_mid) / pl.col("entry_straddle_mid")
    if name.startswith("fwd_ret_dh_"):
        complete = pl.col(f"hedge_days_{horizon}d") == horizon
        hedge = pl.col(f"hedge_pnl_{horizon}d") / pl.col("entry_straddle_mid")
        ret = pl.when(complete).then(ret + hedge)
    panel = panel.with_columns(ret.alias(name))

END_OF = {PRIMARY_LABEL: pl.col("expiration")} | {
    name: pl.col(f"_end_{horizon}d") for name, horizon in HORIZONS.items()
}

# %% [markdown]
# 主要标签在合约规定的日期结算，而非固定若干交易时段后，因此资金占用时长本身是一个分布。第 7.2 节要求在结算时间不固定时报告这一分布：如果有时标签窗口比其他时候长三分之一，它就不是单一期限；该分布范围也是净化间隔和持有成本必须覆盖的内容。下方统计的敞口时长，是交易实际处于市场中的收益区间数：入场比信号晚一个交易时段，因此在交易时段 $e$ 结算的交易，敞口覆盖 $e - t - 1$ 个区间。

# %%
expiry_bar = calendar.select(pl.col("timestamp").alias("expiration"), pl.col("_bar").alias("_e"))
panel = panel.join(expiry_bar, on="expiration", how="left").with_columns(
    (pl.col("_e") - pl.col("_bar") - 1).alias("window")
)
resolution = panel.drop_nulls(PRIMARY_LABEL)
PRIMARY_WINDOW = int(resolution["window"].median())
LONGEST_WINDOW = int(resolution["window"].max())

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.hist(resolution["dte_calendar"].to_numpy(), bins=np.arange(24.5, 36.5, 1), color=COLORS["blue"])
ax.axvline(resolution["dte_calendar"].median(), color=COLORS["copper"], linestyle="--", lw=1.2)
ax.set_xlabel("Calendar days from signal to expiration")
ax.set_ylabel("Trades")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
add_message_title(
    ax,
    "How long a trade is held varies by about a third of its own window",
    subtitle="Dashed line marks the median; the label resolves when the contract expires",
)
show_with_alt(
    fig,
    "Histogram of the calendar days between the signal date and the contract's expiration, "
    "spanning 24 to 36 days. It is lumpy rather than concentrated: tall bars at about 25, 28, "
    "29 to 31, 32 and 35 days, each holding between 34,000 and 68,000 trades, separated by "
    "near-empty bins at 26 and 33. A dashed line marks the median at 30 days. So the same "
    "nominal one-month trade is held for anywhere from three and a half to five weeks.",
)

print(
    f"Settlement: {resolution['dte_calendar'].min()}-{resolution['dte_calendar'].max()} calendar days, "
    f"{resolution['window'].min()}-{LONGEST_WINDOW} sessions of exposure, "
    f"median {PRIMARY_WINDOW}"
)

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 连接操作总会返回某些内容；问题在于它返回的是否真是标签所声称的量。下列每项性质若不成立，都会静默失败并留下看似合理的数字，因此都用断言检查，而非只作描述。
#
# 第二个断言做的是完整核对，而非仅检验一个界限。每一行没有标签，都必须且只能归入一个原因——入场时没有权利金报价、退出时段超出面板末尾、退出日没有所持合约的报价、合约持有路径中并非每天都有报价、到期日晚于标的面板末尾、到期日标的本身未交易，或开仓与到期之间发生公司行动——所有原因的计数之和必须等于数据框的行数。若标签使用了陈旧的退出价，或静默地从相邻合约取了退出价，就会破坏这一等式。
#
# 第三个断言将记录的退出日期与声明期限对应起来。往返构建器会把每个退出日期写入制品，因此 notebook 可以核验而非盲信：将面板日历向前平移该期限后，必须落在同一交易时段；面板数据耗尽时，两者必须同时缺失；整个窗口必须在合约到期日当天或之前结束。

# %%
NO_PREMIUM = pl.col("entry_straddle_mid").is_null()
CAUSES = {
    PRIMARY_LABEL: {
        "no entry premium": NO_PREMIUM,
        "expiry past the underlying panel": pl.col("expiration") > underlying["timestamp"].max(),
        "no underlying close at expiry": pl.col("_close_at_expiry").is_null(),
        "corporate action between entry and expiry": pl.col("_regime_at_expiry")
        > pl.col("_regime_at_entry"),
    }
} | {
    name: {
        "no entry premium": NO_PREMIUM,
        "exit session past the end of the panel": END_OF[name].is_null(),
        "no quote at exit": pl.col(f"exit_straddle_mid_{HORIZONS[name]}d").is_null(),
    }
    | (
        {"incomplete hedge path": pl.col(f"hedge_days_{HORIZONS[name]}d") != HORIZONS[name]}
        if "_dh_" in name
        else {}
    )
    for name in VARIANT_LABELS
}
for name, causes in CAUSES.items():
    # 1. 不完整窗口应为 null，绝不能作为有效数值。
    unlabelled = panel.filter(pl.any_horizontal(*causes.values()))
    assert unlabelled[name].null_count() == unlabelled.height, name

    # 2. 带标签行与各项缺失原因（每行只计一次）合计必须覆盖所有行。
    seen, counts = pl.lit(False), {}
    for cause, cond in causes.items():
        counts[cause] = panel.filter(cond & ~seen).height
        seen = seen | cond
    assert panel.drop_nulls(name).height + sum(counts.values()) == panel.height, (name, counts)

    # 3. 每个记录的退出日期都必须落在声明期限对应的位置，并且处于合约到期日之内。
    #    用 ne_missing 而非 !=，这样两侧均为 null 才算一致；只有一侧为 null 则算不匹配，不会从比较中被丢弃。
    if name in HORIZONS:
        exit_date = pl.col(f"exit_{HORIZONS[name]}d_date")
        assert panel.filter(exit_date.ne_missing(END_OF[name])).height == 0, name
    assert panel.filter(END_OF[name] > pl.col("expiration")).height == 0, name

    # 4. 不从 null 收益推导离散标签——由于本 notebook 只写连续标签，这一点按数据类型自然成立。
    assert panel.schema[name] == pl.Float64, name

    unlabelled = ", ".join(f"{n:,} {c}" for c, n in counts.items())
    print(f"{name}: {panel.drop_nulls(name).height:,} labelled; unlabelled {unlabelled}")

# %% [markdown]
# 下图的位置零表示面板最后一个交易时段。每个标签都应在自己的收尾窗口内降至零，并在此前保持平坦。有效行数这个单一计数无法显示本图捕捉的两类失败：若尾部被填造而非置为 null，曲线会一直保持平坦直到归零；若短期限标签在长期限标签耗尽处停止，两种期限就会在同一位置出现断崖。这里每个标签都在各自深度归零。主要标签归零位置明显更深，因为它要求到期日仍落在标的面板覆盖范围内，这通常约为一个月，而最长固定期限退出仅需十个交易时段。图中只读取标签是否为 null，不读取其值，因此绘制范围包括留出期。

# %%
profile = (
    calendar.select("timestamp", "from_end")
    .join(panel.select("timestamp", *LABEL_NAMES), on="timestamp", how="left")
    .filter(pl.col("from_end") <= 40)
    .group_by("from_end")
    .agg([pl.col(name).is_not_null().mean().alias(name) for name in LABEL_NAMES])
    .sort("from_end")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name in LABEL_NAMES:
    ax.plot(profile["from_end"], profile[name], ds="steps-mid", label=name, **STYLES[name])
ax.axvline(PRIMARY_WINDOW, color=COLORS["neutral"], linestyle=":", lw=1.2)
ax.set_xlabel("Sessions from the end of the straddle panel")
ax.set_ylabel("Share of rows with a non-null label")
ax.set_ylim(-0.05, 1.08)
add_message_title(
    ax,
    "Every label nulls its tail rather than fabricating one",
    subtitle="Dotted line marks the median settlement; a fabricated tail would sit flat across it",
)
ax.legend(loc="center right", frameon=False, fontsize=7)
show_with_alt(
    fig,
    "Step chart of the share of rows carrying a non-null label against how far the row sits "
    "from the end of the straddle panel, from 0 to 40 sessions, one line per label. Each line "
    "is flat at zero across the tail its own horizon cannot reach and then steps up to about "
    "1.0 and stays there: fwd_ret_5d and fwd_ret_dh_5d at 5 sessions, fwd_ret_10d and "
    "fwd_ret_dh_10d at 10, and ret_to_expiry through an intermediate step near 0.42 at 18 "
    "sessions before reaching 1.0 at 20. A dotted line marks the median settlement at 20 "
    "sessions. A fabricated tail would run flat across it instead of stepping.",
)

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布与基准率
#
# 标签的尺度如何？它在不同股票和不同市场阶段中是否具有相同含义？从这里到 G 节的所有计算都只使用开发期，并按每笔交易**结算**的日期截取，而不是按观察到信号的日期截取。12 月第一周卖出的跨式组合会在 1 月到期，因此这两个日期落在边界两侧；若按信号日截取，就会保留其结果由留出期价格决定的行。标签文件本身保留所有行：此处排除的是本 notebook 查看哪些数据，而非它写入哪些数据。

# %%
dev = {
    name: panel.with_columns(END_OF[name].alias("_label_end"))
    .drop_nulls(name)
    .filter(pl.col("_label_end") < HOLDOUT_START)
    for name in LABEL_NAMES
}
for name, frame in dev.items():
    print(f"{name}: {frame.height:,} development rows through {frame['timestamp'].max()}")

# %% [markdown]
# 五个标签放在同一坐标轴上，使用相同分箱和对数计数轴。这里关注的是形状而非尺度：提前平仓会截断分布两端，对冲方向敞口会使分布主体收窄但不移动中心，而持有至到期会保留一条损失幅度可达所收权利金数倍的尾部。坐标轴范围窄于主要标签的取值范围，因此超出范围的行会在下方统计，而不在图中显示。

# %%
bins = np.linspace(-2.0, 1.0, 121)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name in LABEL_NAMES:
    series = dev[name][name]
    label = f"{name}, std {series.std():.2f}"
    ax.hist(series.to_numpy(), bins=bins, histtype="step", label=label, **STYLES[name])
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
ax.set_yscale("log")
ax.set_ylim(top=ax.get_ylim()[1] * 40)
ax.set_xlabel("Return as a fraction of the premium collected")
ax.set_ylabel("Trades per bin, log scale")
add_message_title(
    ax,
    "Carrying to expiration keeps a loss tail the early exits truncate",
    subtitle="Identical bins, development window; trades beyond the axis are counted below",
)
ax.legend(loc="upper left", frameon=False, fontsize=7)
show_with_alt(
    fig,
    "Five overlaid step histograms of label value as a fraction of the premium collected, on "
    "identical bins from -2.0 to +1.0 and a logarithmic count axis. ret_to_expiry is much the "
    "widest, standard deviation 1.04, with a loss tail that runs the full width of the axis at "
    "between 200 and 4,000 trades a bin and a spike of about 4,000 at exactly +1.0, where the "
    "straddle expires worthless and the seller keeps the whole premium. The four early-exit "
    "labels are far narrower, standard deviations 0.16 to 0.35, each peaking near 30,000 "
    "trades just above zero and falling away to nothing by about 0.8 either side. A dashed "
    "line marks zero; trades beyond the axis are counted in the text below.",
)

for name, frame in dev.items():
    beyond = frame.filter(~pl.col(name).is_between(bins[0], bins[-1])).height
    print(
        f"{name}: mean {frame[name].mean():+.4f}, std {frame[name].std():.4f}, "
        f"share positive {(frame[name] > 0).mean():.1%}, {beyond:,} beyond the axis"
    )

# %% [markdown]
# 第 7.2 节要求跟踪基准率随时间的变化。对于在横截面上排序的连续标签，需要稳定的是模型所排序股票之间的离散程度：如果离散程度变化，同一个秩相关对应的收益幅度也会不同。先在每个交易日的股票间计算离散度，再按年平均。若把一年中所有股票—交易日合并后计算一个标准差，就会把面板均值随交易日变化的波动加到每日横截面离散度上；而排名模型的评分只基于后者。

# %%
annual = (
    dev[PRIMARY_LABEL]
    .group_by("timestamp")
    .agg(pl.col(PRIMARY_LABEL).std().alias("dispersion"), pl.len().alias("names"))
    .with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(pl.col("dispersion").mean(), pl.col("names").median())
    .sort("year")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.bar(annual["year"], annual["dispersion"], color=COLORS["blue"], width=0.6)
ax.axhline(
    annual["dispersion"].median(),
    color=COLORS["copper"],
    linestyle="--",
    lw=1.2,
    label="median year",
)
ax.set_xticks(annual["year"].to_list())
ax.set_ylim(0, annual["dispersion"].max() * 1.45)
ax.set_xlabel("Year")
ax.set_ylabel("Cross-sectional std, mean over sessions")
add_message_title(
    ax,
    "The spread a model ranks within is stable across the development years",
    subtitle=f"Daily spread across names in {PRIMARY_LABEL}, averaged over each year",
)
ax.legend(loc="upper right", frameon=False)
show_with_alt(
    fig,
    "Bar chart of the daily cross-sectional standard deviation of ret_to_expiry across names, "
    "averaged over each development year. Four bars: about 0.86 in 2017, 0.78 in 2018, 0.73 in "
    "2019 and 0.78 in 2020, against a dashed line at the median year near 0.78. The whole "
    "range across the four years is under 0.15, so the spread a model ranks within is close to "
    "the same size in every year of the development window.",
)

print(annual.with_columns(pl.col("dispersion").round(3)))

# %% [markdown] tags=["results"]
# 在开发期，持有至到期标签的均值为所收权利金的 -0.0487，标准差为 1.0369；58.5% 的交易盈利：多数头寸到期时仍值得持有，而不值得持有的那些损失幅度是盈利头寸的数倍。改为在 10 个交易时段后平仓，均值为 +0.0552，标准差为 0.3547；对冲该交易的方向敞口后，标准差降至 0.2182，而均值变为 +0.0159——对冲消除了两个方向上的变动。开发期各年间的横截面离散度较稳定，从最平静年份的 0.727 到波动最大的年份的 0.861。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 重叠与有效样本量
#
# 每个交易时段都对一笔持有近一个月的交易采样，会使相邻行共享几乎整个持有窗口，因此行数会高估证据量。两个指标分别用不同单位回答这个问题：重叠衰减得多快，以及将重叠因素计入后这些行还值多少。`effective_sample_size` 按每只股票应用第 7.2 节的平均唯一性加权，因为并发性是单只股票自身重叠交易的属性。
#
# 两项指标都按构建窗口时使用的面板交易日历计数，而不是按各标签碰巧保留的行计数。此处一只股票约有一半交易时段有报价；若跨过缺口直接拼接，就会把毫无重叠的交易配在一起，从而高估重叠程度。
#
# 有必要说明第二个指标背后的加权方式，因为样本量的含义由此决定。交易暴露于市场 $h$ 个交易时段，就会占用这段期间实现的 $h$ 个收益；晚一个交易时段开仓的交易会与之共享其中 $h-1$ 个收益。因此，在没有缺口的时间网格上，一笔交易自身窗口中未被其他交易覆盖的平均比例会收敛到 $1/h$。主要标签按每笔交易自身的敞口时长加权，而不是按中位数时长，因为按中位数窗口加权计算的是样本中不存在的那种交易的重叠程度。

# %%
max_lag = LONGEST_WINDOW + 4
acf = {
    name: panel_autocorrelation(dev[name], name, max_lag=max_lag, bar_col="_bar")
    for name in LABEL_NAMES
}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
lags = np.arange(1, max_lag + 1)
for name in LABEL_NAMES:
    window = PRIMARY_WINDOW if name == PRIMARY_LABEL else HORIZONS[name]
    ax.plot(lags, acf[name], label=name, **STYLES[name])
    ax.axvline(window, color=STYLES[name]["color"], linestyle=":", lw=1.0)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
ax.set_xlabel("Lag in panel sessions")
ax.set_ylabel("Panel autocorrelation")
add_message_title(
    ax,
    "Each label's overlap decays to zero at its own holding window",
    subtitle="Dotted lines mark each holding window; what remains past one is not overlap",
)
ax.legend(loc="upper right", frameon=False, fontsize=7)
show_with_alt(
    fig,
    "Line chart of panel autocorrelation against lag in panel sessions, from 1 to 28, one line "
    "per label, with dotted vertical rules at 5, 10 and 20 marking each label's own holding "
    "window. Every line starts high at lag 1 - about 0.91 for ret_to_expiry and between 0.6 "
    "and 0.85 for the four early-exit labels - and decays to zero at its own window and not "
    "before: the 5-session labels at 5, the 10-session labels at 10, ret_to_expiry at 20. "
    "Beyond that each line sits on the zero rule with only small wiggles, so what is left past "
    "a label's own window is not overlap.",
)

for name in LABEL_NAMES:
    window = PRIMARY_WINDOW if name == PRIMARY_LABEL else HORIZONS[name]
    per_row = {"horizon_col": "window"} if name == PRIMARY_LABEL else {"horizon": window}
    n_rows, n_eff = effective_sample_size(dev[name], bar_col="_bar", **per_row)
    print(
        f"{name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f} against "
        f"{1 / window:.4f} for windows of {window} sessions overlapping fully; "
        f"autocorrelation {acf[name][0]:.3f} at lag one, {acf[name][window - 1]:.3f} at that lag"
    )

# %% [markdown] tags=["results"]
# 主要标签在开发期的 282,470 行对应 22,897 个有效观测，比例为 0.0811，高于完全重叠的 20 个交易时段窗口所对应的 0.0500；这里按每笔交易自身的敞口时长而非中位数加权。差异来自面板稀疏，而非窗口变短：只在约一半交易时段有报价的股票，其并发未平仓交易少于密集网格下的数量；较短标签出于同一原因也高于各自参考值——五个交易时段下为 0.2463，对比 0.2000。自相关从滞后 1 时的 0.915 降至中位窗口长度处的 -0.009，因此净化间隔短于敞口时长会使训练与验证共享同一结果。该间隔由窗口本身决定，而非这些样本量。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基准门槛
#
# 在开发期用一个信号对照主要标签，不做特征工程：信号就是假设所指的方差风险溢价，计算方式为信号日报价的平值隐含波动率减去标的在前一个月实现的波动率。在构建任何特征前先测量一个直观信号的收益，才能让后续的改进有意义。
#
# 有两点决定该差值中已实现波动率这一项是否真如名称所称。它基于拆股调整后的收盘价计算，而且只在股票代码指向同一家公司的连续区段内计算——数据集用 `sec_id` 标记这些区段——因此，公司合并或分拆导致调整因子重置时，不会被误当成市场变动。此外，计算使用市场交易日历，而非每只股票自身有报价的行：股票停牌一个月后，停牌前后各有一行；若按这两行之间的间隔来闭合窗口，得到的就不是标签名称所指的交易时段数。每个身份区段都映射到首末两行之间市场实际开市的交易时段；若窗口跨过股票未交易的时段，就不产生数值。
#
# 信息系数是每个交易时段上的横截面秩相关，再对各交易时段取平均；排名模型正是按这个量评分。若把所有股票—交易日观测合并，则会把横截面关系与时间序列关系混为一谈。库函数返回按时间排序的序列，标准误的计算依赖这一顺序。最小横截面门槛设为中位数的一半，而非固定数量，因此股票池规模改变时含义仍相同。
#
# 标准误使用 Newey-West 估计量校正自相关：相邻观测重复的信息越多，误差条就越宽，而不会把每个观测都视为新证据。这里必须进行校正，因为 IC 序列继承了标签中的交易重叠；连续一个月的交易时段很大程度上是在对同一批交易评分。带宽——即向两侧纳入多少相邻交易时段——按任一交易的最长窗口设置，使其覆盖序列中所有重叠，而不是只覆盖一半。

# %% [markdown]
# 每个证券身份只构建一次交易时段网格，并覆盖该区段首次与末次有报价的交易时段，因此不会给股票上市前或离开后添加行。

# %%
dense = (
    underlying.group_by(["symbol", "sec_id"])
    .agg(pl.col("timestamp").min().alias("_first"), pl.col("timestamp").max().alias("_last"))
    .join(underlying.select("timestamp").unique(), how="cross")
    .filter(pl.col("timestamp").is_between(pl.col("_first"), pl.col("_last")))
    .select("symbol", "sec_id", "timestamp")
    .join(underlying, on=["symbol", "sec_id", "timestamp"], how="left")
)
print(
    f"{underlying.height:,} quoted rows over {dense.height:,} sessions the names were listed "
    f"for: {dense.height - underlying.height:,} sessions a listed name did not trade on"
)

# %%
RV_COL = f"rv_{RV_WINDOW}d"
annualised_rv = pl.col("clean_log_return").rolling_std(RV_WINDOW).over(["symbol", "sec_id"])
realised = (
    reconcile_underlying_log_returns(dense)
    .sort(["symbol", "sec_id", "timestamp"])
    .with_columns((annualised_rv * np.sqrt(SESSIONS_PER_YEAR)).alias(RV_COL))
)
baseline = (
    straddles.select(["timestamp", "symbol", "iv_atm"])
    .join(realised.select(["timestamp", "symbol", RV_COL]).drop_nulls(), on=["timestamp", "symbol"])
    .with_columns((pl.col("iv_atm") - pl.col(RV_COL)).alias("vrp_proxy"))
    .join(
        dev[PRIMARY_LABEL].select(["timestamp", "symbol", PRIMARY_LABEL]),
        on=["timestamp", "symbol"],
    )
    .drop_nulls(["vrp_proxy", PRIMARY_LABEL])
)
median_cross_section = int(baseline.group_by("timestamp").len()["len"].median())
min_obs = median_cross_section // 2

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="vrp_proxy",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # 时间顺序被打乱后，HAC 自协方差就失去意义。
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=LONGEST_WINDOW)

print(
    f"Baseline: implied minus realised volatility against {PRIMARY_LABEL}, {baseline.height:,} rows"
)
print(f"  median cross-section {median_cross_section} names, minimum {min_obs}")
print(f"  sessions scored {stats['n_periods']:,}, mean IC {stats['mean_ic']:.4f}")
print(
    f"  HAC t {stats['t_stat']:.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# 方差风险溢价对持有至到期标签的平均信息系数为 -0.0100，共在至少 123 只股票的横截面上评分 950 个交易时段。符号与假设相反：期权定价相对于近期已实现波动率高得最多的股票，其空头跨式组合收益反而最低。按朴素标准误计算，t 统计量为 -3.21；采用 23 个 Bartlett 滞后的 Newey-West 规则后，t 统计量降至 -1.06，p 值为 0.291——表面上的显著性完全来自把重叠交易当成独立证据。特征必须超过的基准是平均 IC -0.0100，而数据无法将其与零区分开。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 制品与审计记录
#
# 每个标签文件旁边都会写入一个小型 JSON 文件。数月后，读者查看 parquet 文件及据此训练的模型时，会问：模型看到的是否还是同一份数据？文件中数值的短哈希可直接回答这一问题；JSON 的其余内容则说明哈希计算了什么、数据来自哪里——行数、标识每行的列、写入文件的 notebook，以及构建它所依据的数据框哈希。若缺少最后这部分，用更新后的期权链下载文件重新运行，就无法与使用原文件重新运行区分开来。
#
# 一行由日期、名称以及该名称上的期权结构——`instrument_id`——共同标识，因为一个股票代码可能对应多个期权结构；将标签与同一头寸对应的特征连接起来，三者缺一不可。
#
# 模型训练折按标签分别由 `case_studies/utils/cv_window.py` 根据 `config/setup.yaml` 和此处写入的标签 parquet 时间线推导；因此，哪些行进入这些文件，也就决定了折边界落在哪里。

# %%
KEYS = ["timestamp", "symbol", "instrument_id"]
for name in LABEL_NAMES:
    extra = {"market_data": MARKET_DATA_DIGEST} if name == PRIMARY_LABEL else {}
    inputs = {"contract_returns": CONTRACT_DIGEST} | (
        {"hedge_path": HEDGE_DIGEST} if "_dh_" in name else extra
    )
    # 主要标签自带结算日期：对其建模的 notebook 会据此推导每一行标签的终点，而非使用固定期限。
    columns = [name, "dte_calendar"] if name == PRIMARY_LABEL else [name]
    record = write_artifact(
        panel.drop_nulls(name).select(
            "timestamp", "symbol", pl.lit(INSTRUMENT_ID).alias("instrument_id"), *columns
        ),
        LABELS_DIR / f"{name}.parquet",
        keys=KEYS,
        written_by="02_labels",
        inputs=inputs,
    )
    print(f"{name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 第 7.2 节要求为标签定义补齐的记录，每个标签一行，直接使用上文计算值而非手工填写。缓冲期和结果期限分别占一行，因为在此二者是不同的量：缓冲期按日历日声明，必须覆盖最长结算时长；结果期限则是衡量标签重叠所用的期限。

# %%
READERS = {
    PRIMARY_LABEL: "04_model_based_features.py, 05_evaluation.py, and every model and "
    "backtest stage through the shared loaders, as labels.primary",
    "fwd_ret_10d": "90_ic_diagnostic.py",
    "fwd_ret_dh_10d": "05_evaluation.py and 90_ic_diagnostic.py",
}
print(f"\nLabel audit record - cross-validation buffer {LABEL_BUFFER} for every label")
for name in LABEL_NAMES:
    primary, frame = name == PRIMARY_LABEL, dev[name]
    window = PRIMARY_WINDOW if primary else HORIZONS[name]
    exit_leg = "cash settlement at intrinsic value" if primary else "mid of the same contract"
    when = (
        f"variable: {resolution['window'].min()}-{LONGEST_WINDOW} sessions of exposure"
        if primary
        else f"fixed at {window} sessions from entry"
    )
    print(
        f"\n{name}\n  anchor       mid of the straddle sold one session after the signal"
        f"\n  exit         {exit_leg}"
        f"\n  horizon      {window} sessions{' (median)' if primary else ''}"
        f"\n  resolution   {when}"
        f"\n  overlap      {window - 1} sessions shared by consecutive trades in one name"
        f"\n  base rate    mean {frame[name].mean():+.5f}, share positive {(frame[name] > 0).mean():.3f}"
        f"\n  consumed by  {READERS.get(name, 'nothing downstream; written for comparison here')}"
    )

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签包含什么、缺失应由什么解释
#
# 关于本阶段刚写出的文件有两个问题，而现有行只回答其中一个。第一个是各列包含什么——null 值、恰好为零的比例、极端值相对主体的偏离程度，以及是否有常数列。跨过某个阈值会引出解释，但单凭这一点不能得出结论：delta 对冲期权收益*本来就应*呈现厚尾和非对称；这样表述并不等同于实际测量。
#
# 第二个问题是覆盖率，而分母必须来自标签本身以外。**参照集合是 `panel`** ——每个标的上可能开立跨式组合的全部决策日期，这是原则上可能生成标签的日期集合。若将某个标签与其他六个对照，就会掩盖七个标签同时缺失的日期。
#
# 七个标签各自允许缺失的范围不同，这正是关键。固定期限变体采用固定的交易时段数；对每只标的而言，历史末尾最后 `horizon` 个时段不要求有标签。**主要标签没有固定期限** ——每行在各自合约结算时才确定，因此前向窗口长度取决于该合约实际需要的时长；诚实的缺失预算应按观察到的最长窗口设定，而不是用中位数，以免把实际封存窗口的三分之二报告为缺陷。计数按标的分别进行。因此，签核回答的是剩余问题：每个标的自身有效区段内缺失的键。

# %%
expected_keys = (
    panel.select(["timestamp", "symbol"])
    .unique()
    .with_columns(pl.lit(INSTRUMENT_ID).alias("instrument_id"))
)
print(
    f"contract panel: {expected_keys.height:,} (session, underlying) decision keys across "
    f"{expected_keys['symbol'].n_unique()} underlyings and "
    f"{expected_keys['timestamp'].n_unique()} sessions\n"
)
for name in LABEL_NAMES:
    written = panel.drop_nulls(name).select(
        "timestamp", "symbol", pl.lit(INSTRUMENT_ID).alias("instrument_id"), name
    )
    budget, why = (
        (LONGEST_WINDOW, f"variable settlement, longest observed window {LONGEST_WINDOW} sessions")
        if name == PRIMARY_LABEL
        else (HORIZONS[name], f"{HORIZONS[name]}-session forward window past the end of the sample")
    )
    report = quality_report(
        written,
        name=name,
        key_columns=KEYS,
        expected=expected_keys,
        keys=KEYS,
        entity=["symbol", "instrument_id"],
        session="timestamp",
        expected_missing={
            "trailing": (budget, why),
            "interior": (None, "the same contract carries no mid at the far end of the window"),
        },
    )
    render_quality_report(report)

    # 关于内部缺失的声明是一项主张，D 节已构建了检验工具：`CAUSES` 将每一条未标记行准确归入一个原因；对于固定期限标签，此处重要的原因是 `no quote at exit`——开仓时的合约在窗口结束的交易时段没有报价。面板在该日期有一行并不能证明什么，因为那一行是新滚动出来的跨式组合，并非实际持有的合约。因此，内部缺失键是否得到解释，应以归因结果为准。
    interior = report.get("missing_classified")
    if name != PRIMARY_LABEL and interior is not None:
        interior = interior.filter(pl.col("where") == "interior")
        if interior.height:
            # delta 对冲标签还要求该合约在持有路径的每个交易日都有报价，因此此处需计入其两种缺失原因；普通标签只有一种原因。
            reasons = [CAUSES[name]["no quote at exit"]]
            if "incomplete hedge path" in CAUSES[name]:
                reasons.append(CAUSES[name]["incomplete hedge path"])
            unquoted = (
                panel.filter(pl.any_horizontal(*reasons))
                .select("timestamp", "symbol")
                .unique()
                .join(
                    interior.select("timestamp", "symbol"), on=["timestamp", "symbol"], how="semi"
                )
                .height
            )
            print(
                f"  interior: {interior.height:,} key(s) across "
                f"{interior['symbol'].n_unique()} underlyings; the contract entered is unquoted "
                f"where the window needs it for {unquoted:,} of them"
            )
    print()

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 签核
#
# **七个标签均已完成构建；这是唯一一个缺失并非集中在样本首尾的案例研究。** 合约面板包含 627 个标的、1,258 个交易时段上的 360,837 个决策键。覆盖率从 `fwd_ret_5d` 的 98.14% 降至 `fwd_ret_dh_10d` 的 89.75%；几乎所有缺失都在标的自身有效区段*内部*，而不是其最后一个交易时段之后——这与此处其他所有案例研究相反，也是单看覆盖率会掩盖的情况。
#
# 跨式组合收益需要的是窗口两端按**同一份合约**定价；对冲变体还要求中间每个交易时段都有报价。如果某标的的跨式组合在决策日有报价、十个交易时段后却没有报价，就无法生成标签；后一个日期上的面板行对应的是新滚动出来的合约，而非此前持有的那份合约，因此该行的存在不能证明什么。D 节的归因表才能说明原因；根据该表，**内部缺失键中，`fwd_ret_5d` 有 95.6%、`fwd_ret_10d` 有 99.2%、两个 delta 对冲标签均有 100% 得到解释**，因为它们的对冲路径要求每天都有报价，因此更容易且更彻底地失败。
#
# **各期限的覆盖率排序完全符合机制预期。** 十个交易时段的覆盖率低于五个，因为窗口越长，其合约越可能有交易时段无报价；同一期限下，对冲变体低于普通变体，因为它要求每个交易时段都有报价，而不只是两端有报价。`fwd_ret_dh_10d` 的覆盖率为 89.75%，是这两种效应叠加的结果；这取决于期权面板的报价状况，而非本阶段所做的处理。
#
# **主要标签按观测到的最长窗口而非中位数衡量。** `ret_to_expiry` 在各自合约结算时才确定，因此没有固定期限；若按中位数制定缺失预算，会把正确封存窗口的三分之二误报为缺陷。按观测到的最长窗口计算，覆盖率达到 98.03%，仍有 29 个键无法解释。
#
# **七个标签的任何一列都没有跨过分布阈值。** 没有常数列，也没有非有限值。空头跨式组合收益的上界是收取的权利金，下方则无界；因此非对称性和左尾属于该工具本身，而非应进行缩尾处理的异常值。本阶段没有截尾任何数值。
#
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **期权面板上的前向收益，是同一份合约的往返交易，而不是平移价格列。** 30 日平值行每个交易时段对应的都是不同合约，因此平移后求差会把合约变更报告为盈利。应改为在原始期权链中查找实际持有的合约。
# 2. **将每一行未标记数据都归因于一个原因。** 退出时没有报价、入场权利金从未被报价、对冲路径存在缺口、到期日晚于价格面板末尾，这些情况都不会抛出异常；完整核对能够发现单纯计数行数发现不了的问题。
# 3. **按头寸结算日排除留出期。** 若结算日期写在合约中，而非固定为开仓后的若干交易时段，那么结算日就是边界——在留出期前开仓、却在留出期内到期的交易属于留出期交易。
# 4. **持有窗口重叠时，行数会高估证据量。** 有效样本数用行数表示高估了多少；把相同重叠纳入标准误后，原本看似显著的 t 统计量就变成无法与零区分的结果。
# 5. **先检查基准信号的方向，再判断它的强度是否重要。** 在这个股票池中，方差风险溢价的方向与假设相反；只讨论权利金的均值会忽略这一横截面事实。
#
# **已知局限。** 中间价到中间价的定价并非交易者实际获得的价格；入场半价差和佣金在 `15_costs.py` 中扫描。主要标签能避开退出半价差，只是因为现金结算无需平仓交易。delta 对冲在收盘时重新平衡，但没有计入这项操作的成本。股票池包括所有有报价的共同执行价跨式组合；流动性筛选在下游应用，而非在此处应用。基准只有一个信号，即一个月已实现波动率。
#
# **下一步**：`03_financial_features.py` 在同一面板上构建波动率曲面、期限结构和合约状态特征；`05_evaluation.py` 首次将这些特征与此处写入的标签进行比较。
