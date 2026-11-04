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
# <a id="sp-500-equity--option-analytics-label-engineering"></a>
#
# # 标普 500 股票与期权分析：标签工程
#
# 策略从个股上市期权中读取信号，并持有股票，因此这里所有模型预测的都是股票前向收益。本 notebook 构建计算收益所用的价格序列，说明收益取自哪两个价格，检查每个带标签的行是否在同一证券内拥有完整的前向窗口，衡量连续窗口重叠后这些行仍包含多少独立信息，测量最简单的现有信号相对标签已能获得的收益，并为每个标签写出一个文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 使用涵盖拆股和分红的调整因子，以及公司更改股票代码后仍保持不变的标识符，将原始日线 bar 转换为可计算收益的序列
# - 将前向收益表述为策略能够实际成交的两个价格，并在代码中检查每个窗口是否完整且始终位于同一证券内
# - 从收益推导上涨或下跌标签，但不为收益本身无法填充的行虚构类别
# - 在标签结果已知的日期截断诊断，而非在信号被读取的日期截断，确保此处的任何测量都没有看到留出集
# - 使用允许连续标签的前向窗口大部分重叠的标准误，衡量一个未经调整的信号相对标签能获得什么
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中参考、前置条件与产物
#
# 第 7 章第 7.2 节。通过 `load_sp500_daily_bars()` 和 `load_sp500_options_surface()` 读取每日股票 bar 与期权曲面；[`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 已确定这两个加载器的覆盖范围。`config/setup.yaml` 声明标签集合、每个标签的预测期与缓冲区，以及留出集边界。本 notebook 会在 `labels/` 中为每个已声明标签写出一个 parquet 文件，并在旁边保存 `.digest.json` sidecar。[`05_evaluation`](05_evaluation.ipynb) 读取主标签并据此评估工程化特征；模型阶段读取各自训练所用的标签；`case_studies/utils/cv_window.py` 则读取每个文件自身的时间轴，以确定这些模型的训练折和验证折。

# %%
"""标普 500 股票与期权分析——标签工程。"""

from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_sp500_daily_bars, load_sp500_options_surface
from utils.artifact_specs import resolve_label_buffer, resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

# %% [markdown]
# 股票 bar 和期权曲面都是涵盖这五年的授权数据摘录，因此默认窗口覆盖全部数据。缩短窗口会缩短运行时间，但代价是 C 节所用滚动波动率的历史数据减少，也会缩短 E 节及之后所有分析所依据的开发期。

# %% tags=["parameters"]
START_DATE = "2017-01-01"
END_DATE = "2021-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签的所有内容都在 `config/setup.yaml` 中声明，并在此绑定。若在单元格中另行输入预测期或边界，就会复制一份流水线其余部分从文件读取的值；两者中任一处修改时，这两个副本就会不一致。
#
# 此处在不同配置键下声明两个量，多数案例会让它们相等。**结果预测期**表示仓位持有多久，并决定标签由哪两个价格计算。**缓冲区**是滚动前推划分在训练折结束与其后验证折开始之间留出的间隔；由于评估日历采用 NYSE 日历，因此以交易时段计数。若缓冲区短于预测期，训练行的结果可能尚未实现，却紧邻着包含该结果的验证窗口。主标签的缓冲区为 10 个交易时段，预测期为 5 个交易时段，是保证独立性所需间隔的两倍；各变体的缓冲区则恰好等于各自预测期。
# `resolve_label_horizon` 和 `resolve_label_buffer` 分别从不同配置键读取这两个量，H 节会逐个标签记录两者。

# %%
CASE_STUDY_ID = "sp500_equity_option_analytics"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *setup["labels"]["variants"]]
HORIZONS = {
    n: int(resolve_label_horizon(CASE_STUDY_ID, n, setup).rstrip("Dd")) for n in LABEL_NAMES
}
BUFFERS = {n: resolve_label_buffer(CASE_STUDY_ID, n, setup) for n in LABEL_NAMES}
DIRECTION_SOURCE = setup["labels"]["classification_eval_label"]
SCALED_LABEL = next(n for n in LABEL_NAMES if "risk_adj" in n)
PLAIN_RETURNS = [n for n in LABEL_NAMES if n.startswith("fwd_ret_") and n != SCALED_LABEL]
PRIMARY_HORIZON = HORIZONS[PRIMARY_LABEL]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
PERIODS_PER_YEAR = setup["evaluation"]["periods_per_year"]
ENTITY = "sec_id"
IV_COL = "iv_30_atm"
IV_LAG = int(setup["decision"]["iv_feature_lag"].split("_")[0])
RV_WINDOW = 20

print(f"{PRIMARY_LABEL} is the primary label, and every later stage defaults to it. Each label:")
for name in LABEL_NAMES:
    print(
        f"  {name} is held {HORIZONS[name]} trading sessions, and a training fold ends "
        f"{int(BUFFERS[name].rstrip('Dd'))} sessions before its validation fold begins"
    )
print(
    f"The holdout opens {HOLDOUT_START}; each development window ends a label's own horizon of "
    f"sessions earlier, so nothing measured below resolves inside the holdout"
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 这一假设是横截面的，讨论的是对同一家公司两种看法之间的分歧。期权市场为某家公司未来一个月的结果分布定价；股价则反映股票市场今天愿意为它支付多少。主张是：可以根据期权相对于股票随后表现是否定价偏高，对公司进行排序，而且该排序在接下来一周能够带来收益。因此，标签是**股票**的前向收益，而非任何期权的收益：策略读取期权信息，持有股票。
#
# 决策频率由 `setup.yaml` 决定。策略观察星期五收盘，期权相关数值滞后一个交易时段——某个交易时段的曲面汇总标注在该时段收盘时，只有到下一个时段才能据此行动——随后在星期一开盘建仓。这将主要预测期确定为一个交易周。两周变体检验同一信号在组合换手频率减半时是否仍有收益，这是关于成本和换手率的问题，而非第二个假设。波动率缩放变体则检验对不同波动率水平的公司作可比缩放后的目标是否仍支持同一结论。两个方向变体将一周和两周收益改写为分类任务，模型阶段的逻辑回归配置会以此训练。
#
# 标签按每个交易时段采样，而非只在星期五采样：行数因此增加五倍，代价是相邻窗口相互重叠；F 节会衡量这些行的实际信息量。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 标签构建前的准备
#
# **这些是原始成交价格；直接据此计算的前向收益并非有效收益**。每一行包含当天实际记录的 `open` 和 `close`，以及 `adj_factor`；该因子是累计调整因子，用于将价格换算到与该证券其他历史时期可比的口径。拆股、反向拆股、分拆和现金分红都会改变它。相乘后得到的序列中，一拆四不会表现为四分之三的亏损，分红也体现为持有人收到的现金，而不是股价下跌。由于该因子同时纳入分红和拆股，下面的标签衡量的是股东的**总收益**。
#
# 标签不能跨越的实体是**证券**，用于标识它的列是 `sec_id`，而非股票代码。合并或分拆后，股票代码可能重新分配；`adj_factor` 也会随新证券重新开始。因此，若窗口跨过这次更替，就会把一家公司的价格与另一家公司的价格相比较。下方会统计该数据摘录中有多少这类情况；其中大多数更替在序列中没有缺口可供察觉。
#
# `session` 为市场自身的交易时段编号；C、D、F 节都按该编号计数，而非按行数计数：某家公司停牌两周后复牌，其前后两行之间会跨过一段空缺，只有全市场的交易时段索引才能显示这一点。移位前不应用资格筛选，因为一旦从序列中删除行，移位就会按剩余行计数，预测期不再以交易时段衡量，窗口也会悄悄跨过被删掉的内容。时点资格筛选在下游的 `03_financial_features` 中应用。
#
# **构建任何标签前，先按 `setup.yaml::universe` 声明的边界界定投资范围**。`eligibility_rule` 为 `sp500_with_options`；某家公司满足该规则的条件是在期权曲面汇总中有一行记录：本策略读取期权来给股票排序，因此没有上市期权的股票，无论流动性多高都不属于候选对象。股票 bar 摘录的覆盖范围更广，而加载器提供了 `symbols=` 参数，但此前没有调用方传入该参数；若不传，下面的所有计数和标签文件都会包含策略永远无法持有的股票。
#
# 股票名单从期权曲面派生，而非手工列出；随后逐个检查每个名单成员在股票 bar 中是否有记录：能够参与排序的股票必须有可交易价格。
#
# **名单取自整个数据摘录，而非所请求的时间窗口**，因为哪些股票有上市期权是数据集本身的属性。若在 `START_DATE` 之后才派生名单，就会漏掉当时尚未上市的股票，投资范围边界也会随一个文档中允许自由调整的参数而变化。
#
# **名单中有多少股票是数据摘录本身的事实，因此应当报告，而非断言**。`universe.n_assets` 描述的是生产数据集；CI 使用的缩减版摘录按设计只包含少量股票，因此在那里断言数量会因数量少而失败，而非因为数量错误。`tests/test_eoa_universe_roster.py` 会在生产数据上核对该声明；只有在生产数据上进行这项比较才有意义。
#
# 交易时段网格取自**未按投资范围筛选的**数据摘录，因为交易时段属于市场而非投资范围，预测期也按该网格计数。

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
surface = full_surface.filter(window)
extract = full_bars.filter(window)

sessions = extract.select("timestamp").unique().sort("timestamp").with_row_index("session")
sessions = sessions.with_columns(pl.col("session").cast(pl.Int64))
bars = extract.filter(pl.col("symbol").is_in(ROSTER))
prices = (
    bars.join(sessions, on="timestamp")
    .with_columns(
        (pl.col("open") * pl.col("adj_factor")).alias("adj_open"),
        (pl.col("close") * pl.col("adj_factor")).alias("adj_close"),
    )
    .sort([ENTITY, "session"])
)

# 每个标签都记录 `inputs`：否则，针对更新后下载重新运行将无法被识别。
# 该摘要基于经投资范围筛选后的面板计算，也就是实际构建标签所用的面板。
PRICE_COLS = ["symbol", "sec_id", "timestamp", "open", "close", "adj_factor"]
MARKET_DATA_DIGEST = value_digest(bars, PRICE_COLS)
print(f"market_data digest: {MARKET_DATA_DIGEST}")
DECLARED = setup["universe"]["n_assets"]
against = (
    "as universe.n_assets declares"
    if len(ROSTER) == DECLARED
    else f"a reduced extract; universe.n_assets declares {DECLARED}"
)
print(
    f"Universe {len(ROSTER)} names with an option surface ({against}); "
    f"{len(outside)} priced names carry no surface and are excluded ({', '.join(outside)})"
)

pairs = prices.select("symbol", ENTITY).unique()
shared = {
    key: pairs.group_by(key).len().filter(pl.col("len") > 1).height for key in ("symbol", ENTITY)
}
moves = (
    prices.sort(["symbol", "session"])
    .with_columns(
        (pl.col(ENTITY) != pl.col(ENTITY).shift(1).over("symbol")).alias("_moved"),
        pl.col("session").diff().over("symbol").alias("_gap"),
    )
    .filter(pl.col("_moved") & pl.col("_gap").is_not_null())
)

print(f"{prices['symbol'].n_unique()} tickers over {sessions.height:,} sessions")
print(f"{prices.height:,} name-sessions in {prices[ENTITY].n_unique()} securities")
print(
    f"{shared['symbol']} tickers cover more than one security and {shared[ENTITY]} securities "
    f"trade under more than one ticker; {moves.filter(pl.col('_gap') == 1).height} of "
    f"{moves.height} changeovers land on the very next session"
)

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构建
#
# 两个预测期统一采用以下成交约定：
#
# $$r^{(h)}_{i,t} = \frac{C_{i,t+h}}{O_{i,t+1}} - 1$$
#
# 其中，$O$ 和 $C$ 分别是证券 $i$ 的复权开盘价和收盘价，$t+h$ 表示向后数 $h$ 个**交易时段**。信号在 $t$ 日收盘时读取，仓位在下一个开盘时建立，并在 $h$ 个交易时段后的收盘时平仓。这是 `setup.yaml` 在 `decision` 下声明的成交约定；它有意不同于第 7.2 章的收盘到收盘形式：若标签锚定在 $t$ 日收盘，就会把读取信号至首次可成交价格之间的隔夜变动算入策略收益。
#
# 库中的 `fixed_time_horizon_labels` 无法表达这一约定：它从同一价格列中取分子和分母，分母使用 $t$ 时点价格；而此处的分子是收盘价，分母是开盘价。因此下方直接写出构造过程，但沿用该库会采用的规则——只有窗口中的每个价格都存在，且两端恰好相隔 $h$ 个交易时段时，窗口才有效。
#
# 下方三个辅助列都在完整序列上计算，因为只有在删行之前，它们才有意义：`from_end` 表示某行距该证券最后一个交易时段有多远；`session` 是市场自身的交易时段索引；第三列是一时段收益，供缩放标签计算滚动波动率。

# %%
def forward_return(df: pl.DataFrame, horizon: int, name: str) -> pl.DataFrame:
    """计算未来 `horizon` 个交易时段的次日开盘至期末收盘收益；窗口不完整时返回空值。"""
    entry = pl.col("adj_open").shift(-1).over(ENTITY)
    exit_price = pl.col("adj_close").shift(-horizon).over(ENTITY)
    spans_horizon = pl.col("session").shift(-horizon).over(ENTITY) - pl.col("session") == horizon
    return df.with_columns(
        pl.when(spans_horizon & (entry > 0) & (exit_price > 0))
        .then(exit_price / entry - 1)
        .alias(name)
    )


ONE_SESSION = pl.col("session").diff().over(ENTITY) == 1
labels_df = prices.with_columns(
    (pl.len().over(ENTITY) - 1 - pl.int_range(pl.len()).over(ENTITY)).alias("from_end"),
    pl.when(ONE_SESSION).then(pl.col("adj_close").pct_change().over(ENTITY)).alias("_daily_ret"),
)
for label_name in PLAIN_RETURNS:
    labels_df = forward_return(labels_df, HORIZONS[label_name], label_name)

# %% [markdown]
# 缩放变体将一周收益除以此前 20 个交易时段（约一个交易月）实现的波动率，并按 `setup.yaml` 声明的每年交易时段数年化。因此，低波动公用事业股的一周 5% 收益，与半导体股的一周 5% 收益并非同一个目标值。分母有两层保护。日收益只在证券连续两个交易时段都有价格时才有定义；若证券漏掉前一个时段，该日收益为空值。滚动窗口必须包含整整一个月连续收益才会产生值，不会跨过缺口，仿佛中间没有漏过交易时段。其次，若某证券在回看期内完全没有变动，比率就没有定义；这里保留未定义状态，不会用一个导致结果非常大的常数下限替代它。
#
# 方向变体取自相应收益的正负号；`setup.yaml::labels.classification_eval_label` 指定了具体使用哪个收益。**该单元格的关键是外层 `when` 中的保护条件**。在 Polars 中，空值谓词不等于真，因此 `when(ret > 0).then(1).otherwise(0)` 会在收益为空处写入一个确定的 0——也就是每个证券最后一周那些根本没有前向窗口的行。这些行之后无法删除，因为写入的值不是空值，而是错误的值。

# %%
trailing_rv = pl.col("_daily_ret").rolling_std(RV_WINDOW).over(ENTITY) * PERIODS_PER_YEAR**0.5
labels_df = labels_df.with_columns(trailing_rv.alias("_trailing_rv"))
labels_df = labels_df.with_columns(
    pl.when(pl.col("_trailing_rv") > 0)
    .then(pl.col(PRIMARY_LABEL) / pl.col("_trailing_rv"))
    .alias(SCALED_LABEL)
)
for label_name, source in DIRECTION_SOURCE.items():
    sign = pl.when(pl.col(source).is_not_null()).then((pl.col(source) > 0).cast(pl.Int32))
    labels_df = labels_df.with_columns(sign.alias(label_name))

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 移位总会返回某个值；关键在于返回值是否真的是标签所声称的量。下列各项检查若失败都不会抛出异常，只会留下看似合理的数值，因此每一项都用断言检查，而不只作文字描述。
#
# 第二项断言要求完整核对，而非只检查上下限。每个没有标签的行都必须且只能归因于一种原因——证券序列尾部、窗口两端之间存在缺口，或一端价格缺失——并且这些原因的计数之和必须等于数据框的行数。标签若跨越证券边界，或较短标签被较长标签的空值集合遮蔽，就会破坏这一等式。
#
# 第三项断言限制带标签窗口可以覆盖的日历时长，从而按日历检验交易时段计数，而非用交易时段数自我核对：按每周五个交易时段计算，$h$ 个交易时段约跨越 $7h/5$ 个日历日，再加一周以容纳交易所假日。某证券停交易一年后再复牌，会产生远超任何假日模式所能解释的窗口跨度。

# %%
for label_name in [*PLAIN_RETURNS, SCALED_LABEL]:
    horizon = HORIZONS[label_name]
    checked = labels_df.with_columns(
        (pl.col("timestamp").shift(-horizon).over(ENTITY) - pl.col("timestamp"))
        .dt.total_days()
        .alias("_span")
    )
    tail = pl.col("from_end") < horizon
    holed = pl.col("session").shift(-horizon).over(ENTITY) - pl.col("session") != horizon
    unfilled = ~tail & ~holed & pl.col(label_name).is_null()
    warm_up = unfilled & pl.col(PRIMARY_LABEL).is_not_null() & (label_name == SCALED_LABEL)
    causes = {"no forward window": tail, "a hole in the window": ~tail & holed}
    causes |= {"no trailing volatility yet": warm_up, "a missing price": unfilled & ~warm_up}
    labelled = checked.drop_nulls(label_name)

    # 1. 前向窗口不完整时必须为空值，不能产生数值。
    assert checked.filter(tail)[label_name].null_count() == checked.filter(tail).height
    # 2. 已标注行与各类缺失原因合计必须覆盖所有行，且每个原因只计一次。
    counts = {cause: checked.filter(cond).height for cause, cond in causes.items()}
    assert labelled.height + sum(counts.values()) == checked.height, (label_name, counts)
    # 3. 已标注窗口覆盖的日历日数不得超过仅由假日所能解释的范围。
    tolerance = -(-horizon * 7 // 5) + 7
    assert labelled.filter(pl.col("_span") > tolerance).height == 0, label_name
    unlabelled = ", ".join(f"{n:,} with {cause}" for cause, n in counts.items() if n)
    print(
        f"{label_name}: {labelled.height:,} labelled, spans up to {labelled['_span'].max()}d "
        f"against a {tolerance}d tolerance; unlabelled {unlabelled}"
    )

# 4. 不得从空值收益推导方向标签。
for label_name, source in DIRECTION_SOURCE.items():
    fabricated = labels_df.filter(pl.col(source).is_null() & pl.col(label_name).is_not_null())
    assert fabricated.height == 0, (label_name, fabricated.height)
    print(f"{label_name}: the sign of {source}, and null wherever {source} is")

# %% [markdown]
# 下方位置 0 表示每个证券自身序列的最后一个交易时段。非空比例必须恰好在最后 `horizon` 个位置降为 0，并在更早的位置保持平坦；每个方向标签也必须与其来源收益同时变为空值。有效行的总数无法显示这两类问题：若尾部被写成确定的 0，它就会被计为有效；较短标签若被较长标签的空值集合遮住，计数也会看起来与较长标签相同。该图只读取哪些行为空值，从不查看标签值，因此覆盖整个数据摘录，而不局限于 E 至 G 节所用的开发窗口。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZONS.values()) + 3)
    .group_by("from_end")
    .agg([pl.col(n).is_not_null().mean().alias(n) for n in LABEL_NAMES])
    .sort("from_end")
)
family = {5: COLORS["blue"], 10: COLORS["amber"]}
styles = {n: dict(lw=1.8, color=family[HORIZONS[n]]) for n in LABEL_NAMES}
styles |= {n: dict(marker="o", ms=7, mfc="none", ls="none", **styles[n]) for n in DIRECTION_SOURCE}
styles[SCALED_LABEL] = dict(lw=1.4, ls="--", color=COLORS["copper"])

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for label_name in LABEL_NAMES:
    ax.plot(profile["from_end"], profile[label_name], label=label_name, **styles[label_name])
for horizon, colour in family.items():
    ax.axvline(horizon - 0.5, color=colour, linestyle=":", lw=1)
ax.set_xlabel("Sessions from the end of each security's own series")
ax.set_ylabel("Share of securities with a non-null label")
ax.set_ylim(-0.05, 1.15)
add_message_title(
    ax,
    "Every label nulls exactly its own horizon of trailing sessions",
    subtitle="Dotted lines mark each horizon; a fabricated tail would sit flat across it",
)
ax.legend(loc="center left", frameon=False, fontsize=8)
show_with_alt(fig, "Non-null rate of each label by position from the end of a security's series.")

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布与基准比例
#
# 每个标签的尺度是多少？它在不同公司和不同时期是否含义一致？从本节到 G 节的所有计算都只使用开发窗口；窗口按每个标签结果**已知**的日期截断，而非按读取信号的日期截断。留出集开始前不久观测到的行，结果仍可能在留出集内实现，因此按观测日期筛选会把留出集结果留在诊断中。由于预测期不同，每个标签都按自身结果实现边界截断。标签文件仍保留所有行：截断限制的是本 notebook 查看哪些数据，而非文件写入哪些行。

# %%
dev = {
    name: labels_df.with_columns(
        pl.col("timestamp").shift(-horizon).over(ENTITY).alias("_label_end")
    )
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop_nulls(name)
    for name, horizon in HORIZONS.items()
}
for label_name, frame in dev.items():
    print(f"{label_name}: {frame.height:,} development rows through {frame['timestamp'].max()}")

# %% [markdown]
# 两个收益标签绘制在同一坐标轴上，使用相同分箱和对数计数轴。图要支持的是形状上的主张，而非宽度——宽度由两个离散度统计量表达：较长预测期会在分布主体的整个范围内增加概率质量，而不只是增加尾部质量。坐标轴关于零对称，但范围窄于两个标签各自的取值范围，因此超出坐标轴的行会在下方计数，而不绘出。

# %%
bins = np.linspace(-0.15, 0.15, 81)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
hist_styles = (dict(color=COLORS["amber"]), dict(color=COLORS["blue"], histtype="step", lw=2))
for label_name, style in zip(PLAIN_RETURNS[::-1], hist_styles, strict=True):
    series = dev[label_name][label_name]
    ax.hist(series.to_numpy(), bins=bins, label=f"{label_name}, std {series.std():.3f}", **style)
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
ax.set_yscale("log")
ax.set_xlabel("Forward total return on the adjusted share price")
ax.set_ylabel("Rows per bin, log scale")
add_message_title(
    ax,
    "The longer horizon adds mass across the whole body, not only the tails",
    subtitle="Identical bins, development window; rows beyond the axis are counted below",
)
ax.legend(loc="upper left", frameon=False)
show_with_alt(fig, "Histograms of the two forward-return labels on identical bins, log counts.")

for label_name in [*PLAIN_RETURNS, SCALED_LABEL]:
    series, on_axis = dev[label_name][label_name], label_name != SCALED_LABEL
    beyond = f", {int((series.abs() > bins[-1]).sum()):,} rows beyond the axis" if on_axis else ""
    print(f"{label_name}: std {series.std():.5f}, kurtosis {series.kurtosis():.2f}{beyond}")
short, long_ = (dev[n][n].std() for n in PLAIN_RETURNS)
root_h = (HORIZONS[PLAIN_RETURNS[1]] / PRIMARY_HORIZON) ** 0.5
print(f"width ratio {long_ / short:.2f} against {root_h:.2f} under square-root-of-horizon scaling")

# %% [markdown]
# 缩放变体的单位是相对于个股自身波动率的倍数，而非收益，因此不会画在上方的收益坐标轴中，而是打印其分布宽度。缩放的作用可从峰度看出：一家公司的一周 5% 变动可能很普通，对另一家公司却很极端；若不缩放就合并，最高波动股票的普通周变动会落在模型看来像目标极端值的位置。

# %% [markdown]
# 第 7.2 章要求跟踪基准比例随时间的变化。对于在横截面上排序的连续标签，需要保持稳定的是模型排序所处的收益离散程度；若其不稳定，相同的秩相关就对应不同的收益幅度。应先逐个交易时段计算公司间的离散程度，再按年取平均。若将一年内所有“公司-交易时段”合并后计算一个标准差，就会把市场均值逐时段的变动也加到单个时段的公司间离散程度中；而排序模型只按后者评分。对于方向标签，对应的问题是正类行的比例，也是分类器阈值所参照的基准。


# %%
def annual_profile(name: str) -> pl.DataFrame:
    """逐年统计：收益标签为每个交易时段的公司间离散程度，方向标签为正类占比。"""
    frame = dev[name].with_columns(pl.col("timestamp").dt.year().alias("year"))
    if name in DIRECTION_SOURCE:
        return frame.group_by("year").agg(pl.col(name).mean().alias("value")).sort("year")
    return (
        frame.group_by("timestamp", "year")
        .agg(pl.col(name).std().alias("value"))
        .group_by("year")
        .agg(pl.col("value").mean())
        .sort("year")
    )


annual = {n: annual_profile(n) for n in [*PLAIN_RETURNS, *DIRECTION_SOURCE]}

# %% [markdown]
# 两个面板共用年份轴，便于在两边识别同一时期。右侧虚线标示正负各半的分界；在模型看到标签之前，方向标签取值均分时不包含任何信息。正类占比若接近该参照值，坐标轴就不能从零开始，因此右图将其画成相对于参照线的序列，而非用柱状图基线承载比较。

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"], layout="tight")
for offset, name in zip((-0.2, 0.2), PLAIN_RETURNS, strict=True):
    table = annual[name]
    axes[0].bar(
        table["year"] + offset, table["value"], 0.4, color=family[HORIZONS[name]], label=name
    )
for name in DIRECTION_SOURCE:
    table = annual[name]
    axes[1].plot(
        table["year"], table["value"], "o-", ms=4, color=family[HORIZONS[name]], label=name
    )
axes[1].axhline(0.5, color=COLORS["neutral"], linestyle="--", lw=0.8)
axes[1].set_ylim(0.45, 0.65)
axes[0].set_ylabel("Cross-name spread, mean over sessions")
axes[1].set_ylabel("Share of rows in the positive class")
for ax, loc in zip(axes, ("upper left", "lower left"), strict=True):
    ax.set_xticks(annual[PRIMARY_LABEL]["year"].to_list())
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(loc=loc, frameon=False, fontsize=8)
add_message_title(
    axes[0],
    "Neither the spread nor the positive-class share holds still",
    subtitle="Development window; the dashed line marks an even split",
)
fig.tight_layout()
show_with_alt(fig, "Annual cross-name dispersion and annual positive-class share, by label.")

for label_name, table in annual.items():
    peak, low = (table.sort("value", descending=d).row(0, named=True) for d in (True, False))
    print(
        f"{label_name}: {low['value']:.4f} in {low['year']} rising to {peak['value']:.4f} in {peak['year']}"
    )

# %% [markdown] tags=["results"]
# 在开发窗口中，一周标签的标准差为 0.04697，两周标签为 0.06540，二者之比为 1.39，而平方根预测期缩放预期为 1.41；将一周标签除以每只股票的滚动波动率后，峰度从 16.48 降至 7.16。离散程度和基准比例都不稳定：一周标签的日度公司间离散程度从 2017 年的 0.0285 变至 2020 年的 0.0476；周收益为正的比例则从 2018 年的 0.5070 变至 2019 年的 0.5783。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 窗口重叠与有效样本量
#
# 对多时段标签逐时段采样，会使相邻行共享大部分前向窗口，因此行数会夸大证据量。两个测量用不同单位回答这个问题：重叠衰减得有多快，以及按重叠折算后这些行相当于多少独立观测。`effective_sample_size` 按每个证券分别应用第 7.2 章的平均唯一性加权，因为并发性是单个证券自身重叠窗口的属性。
#
# 两项测量都基于 `session` 计数，也就是构建标签时使用的网格，而非基于开发期数据框中剩余行的位置计数。若跨过证券自身的停交易缺口进行拼接，就会把没有任何重叠的窗口配成一对，并夸大实际重叠程度。

# %%
max_lag = max(HORIZONS.values()) + 4
acf = {
    name: panel_autocorrelation(
        dev[name], name, max_lag=max_lag, bar_col="session", entity_col=ENTITY
    )
    for name in PLAIN_RETURNS
}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
lags = np.arange(1, max_lag + 1)
for label_name in PLAIN_RETURNS:
    colour = family[HORIZONS[label_name]]
    ax.plot(lags, acf[label_name], "o-", ms=3, c=colour, lw=1.8, label=label_name)
    ax.axvline(HORIZONS[label_name], color=colour, linestyle=":", lw=1.5)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
ax.set_xlabel("Lag in trading sessions")
ax.set_ylabel("Panel autocorrelation")
add_message_title(
    ax,
    "The overlap in each label decays to zero at its own horizon",
    subtitle="Dotted lines mark each horizon; what remains past one is not overlap",
)
ax.legend(loc="upper right", frameon=False)
show_with_alt(fig, "Panel autocorrelation of both return labels against lag in trading sessions.")

# %% [markdown]
# 第二项测量将同一重叠折算成行数。平均唯一性按前向窗口中没有被同期其他标签覆盖的部分为每行加权；加总权重后，便得到该数据框相当于多少个独立观测。预测期为 h 的标签消耗窗口内实现的 h 个收益，而晚一个交易时段的相邻标签与其共享 h−1 个收益。因此，平均唯一性趋近于 1/h，下方报告的比率也趋近于该值。

# %%
for label_name, horizon in HORIZONS.items():
    n_rows, n_eff = effective_sample_size(
        dev[label_name], horizon=horizon, bar_col="session", entity_col=ENTITY
    )
    print(
        f"{label_name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f} against "
        f"{1 / horizon:.4f} for windows overlapping this fully"
    )
for label_name in PLAIN_RETURNS:
    decay, horizon = acf[label_name], HORIZONS[label_name]
    print(
        f"{label_name}: autocorrelation {decay[0]:.3f} at lag one, {decay[horizon - 1]:.3f} at lag {horizon}"
    )

# %% [markdown] tags=["results"]
# 一周标签在开发期有 503,079 行，相当于 101,099 个有效观测；比率为 0.2010，而完全重叠的五时段窗口对应 0.2000。两周标签有 500,062 行，相当于 50,548 个有效观测；比率为 0.1011，而参照值为 0.1000。两者都略高于参照值，因为证券停止交易会使窗口重叠提前结束。一周标签的面板自相关从滞后 1 的 0.772 降至滞后 5 的 −0.051；两周标签则从滞后 1 的 0.891 降至滞后 10 的 0.005。折所需的清除间隔由前向窗口本身决定，而非由这些计数决定。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基准下限
#
# 在开发窗口上用一个信号对照主标签，不作特征工程：采用[`01_feasibility_analysis`](01_feasibility_analysis.ipynb)此前测量过其持续性的 30 日平值隐含波动率，按 `setup.yaml::decision.iv_feature_lag` 声明的交易时段滞后，并直接读取原值。`03_financial_features` 中所有期权衍生特征都由该数值构建，因此这些特征必须超过它这一基准；先测量此基准，后续的改进才有意义。
#
# 滞后以证券内的市场交易时段计数，而非按曲面中的行数计数。曲面的覆盖范围按月波动，因此在覆盖较窄的周，某只股票上一条报价可能已是两周前；若直接按曲面自身的行移位，模型就会把两周前的波动率当成昨天的数值。先将曲面连接到密集的价格面板，就会把缺失交易时段显式表示为空值，再由保护条件将其剔除。
#
# 信息系数是每个交易时段的横截面秩相关，并对各时段取平均；这是排序模型的评分量。若将所有“公司-交易时段”合并，就会把横截面主张与时间序列主张混为一谈。计算标准误前会先将序列按时间排序，因为该标准误由相邻交易时段之间的相关性构成。
#
# 只有在报价股票数达到最低要求时，才对该交易时段评分；只有少数公司的相关性只是噪声。最低要求设为横截面中位数的一半，而非固定数量，因此在规模不同的投资范围中含义相同。低于该下限的时段会从统计量中剔除；下方打印的数量就是窗口内实际评分的交易时段数。标准误采用 HAC 调整，因为逐时段相关性序列继承了标签窗口的重叠；朴素统计量会将同一周收益的连续五个交易时段错误地当成五份独立证据。

# %%
signal_panel = (
    prices.select("timestamp", "symbol", ENTITY, "session")
    .join(surface.select("timestamp", "symbol", IV_COL), on=["timestamp", "symbol"], how="left")
    .sort([ENTITY, "session"])
    .with_columns(
        pl.when(ONE_SESSION).then(pl.col(IV_COL).shift(IV_LAG).over(ENTITY)).alias("signal")
    )
    .drop_nulls("signal")
)
baseline = dev[PRIMARY_LABEL].join(
    signal_panel.select("timestamp", "symbol", "signal"), on=["timestamp", "symbol"], how="inner"
)
min_obs = int(baseline.group_by("timestamp").len()["len"].median() // 2)

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="signal",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # 在被打乱的时间轴上计算 HAC 自协方差没有意义。
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=PRIMARY_HORIZON)

print(
    f"Baseline: {IV_COL} lagged {IV_LAG} session against {PRIMARY_LABEL}, "
    f"{baseline.height:,} rows, minimum cross-section {min_obs} names\n"
    f"  sessions scored {stats['n_periods']:,} of the {ic.height:,} in the window, "
    f"mean IC {stats['mean_ic']:.4f}\n"
    f"  HAC t {stats['t_stat']:.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# 滞后平值隐含波动率相对一周标签的平均信息系数为 −0.0072。开发窗口的 1,001 个时段中，每个时段至少有最低横截面要求的 130 个名称报价，因此 1,001 个时段都参与评分。朴素标准误对应的 t 统计量为 −0.93；Newey–West 规则在此选取 6 阶滞后，高于仅由预测期所需的 4 阶；HAC 统计量为 −0.50，p 值为 0.614。特征必须超过的基准是数据无法与零区分的平均 IC，因此它的正负号也不携带信息。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 产物与审计记录
#
# 本 notebook 会在每个标签文件旁边写一个较小的 JSON 文件 `<label>.digest.json`，供后续阶段检查所读取的标签是否仍包含其构建时对应的数值。文件通过**摘要（digest）**：它是对文件中数值生成的短哈希，任一数值变化都会使其改变；相同数值重新写入则保持不变。sidecar 记录该摘要、行数、列、键列、写出文件的 notebook，以及构建标签所用价格数据的摘要。最后一项将标签绑定到特定数据版本；若没有它，针对已刷新的下载重新运行，看起来会与针对同一版本重新运行完全一样。
#
# 键由 `timestamp` 和 `symbol` 组成，是所有下游文件执行连接所用的字段对。`sec_id` 是构建标签时使用的实体标识，不会写入该文件。
#
# 用于训练模型的折由 `case_studies/utils/cv_window.py` 按标签分别生成，依据是 `config/setup.yaml` 及此处写出的标签 parquet 时间轴。因此，哪些行进入这些文件会决定折边界落在哪里。

# %%
KEYS = ["timestamp", "symbol"]
for label_name in LABEL_NAMES:
    record = write_artifact(
        labels_df.select([*KEYS, label_name]).drop_nulls(),
        LABELS_DIR / f"{label_name}.parquet",
        keys=KEYS,
        written_by="02_labels",
        inputs={"market_data": MARKET_DATA_DIGEST},
    )
    print(f"{label_name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 第 7.2 章要求每个标签定义都附有审计记录。这里每个标签一行，根据上方计算出的值生成，而非手工填写。由于本案例将预测期和缓冲区分开，两者会分别打印。

# %%
readers = {
    PRIMARY_LABEL: "05_evaluation.py, which scores the features against it, and the model stages"
}
print("\nLabel audit record")
for label_name, horizon in HORIZONS.items():
    frame, source = dev[label_name], DIRECTION_SOURCE.get(label_name)
    anchor = f"the sign of {source}" if source else "the adjusted open of the session after t"
    buffer_sessions = int(BUFFERS[label_name].rstrip("Dd"))
    print(
        f"\n{label_name}\n  anchor       {anchor}"
        f"\n  horizon      {horizon} trading sessions, against a {buffer_sessions}-session fold buffer"
        f"\n  resolution   fixed at the close of t+{horizon}; daily bars need no tie-break"
        f"\n  overlap      {horizon - 1} sessions shared by consecutive rows"
        f"\n  base rate    mean {frame[label_name].mean():+.5f}, std {frame[label_name].std():.5f}"
        f"\n  consumed by  {readers.get(label_name, 'the model stages, as a variant')}"
    )

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签覆盖哪些内容，以及哪些内容不应有值
#
# 上述各节依据每个标签自身的定义进行检查：符号是否与收益一致，来源为空时是否没有虚构数值，末尾时段是否按规则留空。本节则提出两个关于文件本身而非规则的问题。
#
# 第一个问题是各标签的分布情况：空值有多少、恰为零的值有多少、极端值离分布主体有多远。收益大量集中于零是缺陷；而方向标签若类别均衡，零附近的占比则是预期形态。因此检查会报告该数值，本 notebook 会说明它属于哪种情况。
#
# 第二个问题是覆盖率，其分母不能是标签本身。**参照对象是 `bars`**，即名单中的证券实际交易过的每个时段；原则上，这些时段都可以计算前向收益。将某个标签与其他标签的并集比较，会掩盖五个标签同时缺失的时段；与价格面板比较则不会。
#
# 单独看百分比不能得出结论，因此每个标签还会声明它可以*在哪些位置*缺失，以及最多允许缺失多少；报告应根据该声明解读，而非只看原始数字。证券自身历史末尾的 `horizon` 个交易时段无需有前向收益，因为实现该收益所需价格已超出样本末尾；风险调整变体还会在滚动波动率窗口填满之前缺失。二者均按证券计数，因此较晚进入的证券也会在自身日期上经历预热期。最终核验要说明的不是预期短缺，而是残差：证券自身历史跨度内、无法由任何窗口长度解释的缺失键，以及缺失量超过机制允许范围的证券。

# %%
expected_keys = bars.select(KEYS).unique()
print(
    f"price panel: {expected_keys.height:,} traded (symbol, session) keys across "
    f"{expected_keys['symbol'].n_unique()} securities and "
    f"{expected_keys['timestamp'].n_unique()} sessions\n"
)
for label_name in LABEL_NAMES:
    written = labels_df.select([*KEYS, label_name]).drop_nulls()
    budget: dict[str, tuple[int | None, str]] = {
        "trailing": (
            HORIZONS[label_name],
            f"{HORIZONS[label_name]}-session forward window past the end of the sample",
        )
    }
    if label_name == SCALED_LABEL:
        budget["leading"] = (
            RV_WINDOW,
            f"{RV_WINDOW}-session trailing realized volatility in the denominator",
        )
    render_quality_report(
        quality_report(
            written,
            name=label_name,
            key_columns=KEYS,
            expected=expected_keys,
            keys=KEYS,
            entity="symbol",
            session="timestamp",
            expected_missing=budget,
        )
    )
    print()

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 最终核验
#
# **价格面板覆盖 633 个证券和 1,259 个交易时段，共有 632,602 个实际交易键；每个标签输出的键都来自该面板，且没有多出其他键，也没有任何列越过分布阈值**。三个覆盖率之间的差异都符合各标签定义所预期的范围，这正是先声明缺失预算再报告数值的意义：97.53% 和 99.50% 都是完整的；只看百分比的读者无法看出这一点。
#
# - **`fwd_ret_5d` 和 `fwd_dir_5d` 的覆盖率为 99.50%**。缺失的 3,159 个键中，有 3,071 个位于证券自身历史末尾；每只证券中位数恰好缺 5 个，对应声明的 5 时段预测期。前向窗口延伸到样本末尾之外，没有未来价格可供计算；将这些行留空说明封存规则正常工作，若填入数值就只能是虚构的。
# - **`fwd_ret_10d` 和 `fwd_dir_10d` 的覆盖率为 99.01%**，同样因历史末尾缺失 6,087 个键；每只证券中位数缺 10 个，对应 10 时段预测期。预测期翻倍会损失两倍历史；这是选择预测期所付出的代价，应当显式查看而非假定。
# - **`fwd_ret_risk_adj_5d` 的覆盖率为 97.53%**，且它是唯一需要在序列*两端*都留空的标签。它与普通收益一样，因 5 时段预测期在末尾缺失 3,070 个键；还因每个证券序列开头缺失 12,187 个键，中位数恰好为 20 个交易时段——分母中的滚动实现波动率在其 20 时段窗口填满前没有定义。608 个证券中只有两个缺失超过 20 个时段，这两只证券合计缺 27 个键。**模型阶段以该标签进行选择**，因此读者应知道，它衡量的决策数比旁边的普通五时段收益少 2%，缺少的都是最早期决策。
#
# **没有机制能够解释的残差，在缺失最多的标签中为 350 个键，在主标签中为 88 个键**。这些残差由两种情况构成，规模都不足以改变任何结果。少数证券完全没有标签：10 时段预测期涉及 7 个证券，5 时段涉及 3 个；它们在面板中的整个存续期都短于预测期，例如某只股票只有 4 个交易时段，就没有第五个时段可供计算收益。其余缺失位于证券自身历史跨度内，中位数为每只证券一个预测期的长度；前向窗口跨过证券停交易的缺口时就会产生这种情况。即使在最极端的标签中，它们也只占面板的 0.06%，不会改变折、拟合或排序；报告这些残差，是因为无人说明的残差若增长，也无人会注意到。
#
# **两个方向标签中正类占比都接近一半，且没有触发任何检查**。二元的下跌/上涨指标本就应接近均分；若占比远离一半，就说明符号约定或空值处理有误，因此要打印该数值而非仅作假设。两个标签的比例都略低于一半，反映了样本中股票上涨时段多于下跌时段的权益市场漂移。零值占比上限用于捕捉几乎全为零的*收益*；该上限有意设得较宽，不会误报本来就应约有一半零值的方向标签。
#
# **收益标签具有厚尾，且几乎从不恰好为零**。这正是日频前向股票收益的分布特征，也是设置风险调整变体的原因。此处不做 winsorize 缩尾；模型如何处理尾部是下游建模阶段的选择。
#
# **没有标签列为常量，也没有任何标签含非有限值**。上方对这两类情况都进行了无条件检查，而五个标签中均未出现。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **在原始股票面板上，写标签前先重建可交易价格序列**。拆股、分拆或股票代码转给另一家公司，都会保留原始价格，却使跨事件计算的收益失去意义，而且都不会抛出异常。
# 2. **在代码中检查窗口，并核对每个未标注行的原因**。窗口不完整、证券序列有缺口、窗口跨越证券身份变化，都可能静默地产生错误结果；要求各项原因相加后与总行数一致的核对，能够发现单纯计数会漏掉的问题。
# 3. **在显式空值保护下构造离散标签**。对空值收益作比较会得到 false，而不是空值，因此未经保护的写法会在每个无法计算收益的行上写入一个确定类别，之后的 `drop_nulls` 也无法发现它。
# 4. **按标签结果实现的日期截断诊断，而非按观测日期截断**。留出集开始前观测、但结果在留出集内实现的行仍属于留出集，因此每个标签可用边界应按其自身预测期从留出集日期向前回溯，并以交易时段计数。
# 5. **前向窗口重叠时，行数会夸大证据量**。有效样本数说明夸大了多少；它不决定清除间隔，前向窗口才决定。
#
# **已知局限**。由于调整因子同时纳入分红和拆股，这里的标签是股票持有人的总收益；若策略只计入价格收益，衡量的就是略有不同的目标。投资范围包含所有有期权曲面数据的股票，这是 `universe.eligibility_rule` 所声明的规则，而非按时点流动性筛选：股票只要有上市期权就会进入，不要求成交量达到某个水平。时点资格筛选由 `03_financial_features` 处理。缺口规则检查证券在市场日历上的交易位置，因此能发现缺失时段，却不会识别某个时段股票虽然有交易但流动性极低。基准只使用一个直接从曲面读取的信号，不按股票通常的波动率水平调整。
#
# **下一步**：`03_financial_features.py` 会使用相同的两个数据源构建波动率曲面、方差溢价、偏度和股票动量特征。`05_evaluation.py` 会首次将这些特征与此处写出的主标签进行评分。
