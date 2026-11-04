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
# <a id="nasdaq-100-microstructure-label-engineering"></a>
#
# # NASDAQ-100 微观结构：标签构造
#
# 本案例研究中的每个模型都预测此处定义的标签，因此标签中的错误会在产生时不被察觉，并传递到之后的每一项指标和回测。
# 本笔记本确定执行约定，证明每个带标签行的前向窗口都完整位于一个计划交易时段内，测量这些行包含多少独立信息，
# 确定特征需要超过的基准，并写出评估和建模阶段读取的标签文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 将日内前向收益写成执行约定——持仓在哪根 bar 开仓、在哪根 bar 平仓——而不是用行偏移表示
# - 测量计算期限所依据的 bar 网格，并据此把声明的时长换算成 bar 数，而不是假设两者一致
# - 通过断言确认每个标签窗口都完整落在一个交易时段内，而不是只作文字说明
# - 用衰减和有效行数两种方式，为逐 bar 标签中的重叠定价
# - 在计入重叠影响的标准误下，确定特征必须超过的基准
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书籍对应内容、前置要求和产物
#
# 第 7 章第 7.2 节。通过 `load_nasdaq100_bars()` 读取 AlgoSeek 分钟 bar 和 NBBO 报价；其数据覆盖情况由
# [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 确认；同时读取 NYSE 交易日历和
# `config/setup.yaml`，其中声明了候选范围、标签集合、期限和留出边界。写出 `labels/fwd_ret_5m.parquet`、
# `labels/fwd_ret_15m.parquet`、`labels/fwd_ret_60m.parquet` 和 `labels/fwd_dir_15m.parquet`，
# 每个文件旁都附有一个 `.digest.json` 侧车文件。[`05_evaluation`](05_evaluation.ipynb) 会将这些文件与特征面板关联；
# 从 `06_linear` 开始的建模笔记本则通过 `utils.modeling.load_modeling_dataset` 加载主标签。
# `03_financial_features.py` 不读取这些文件：它直接从 bar 构造特征，并将关联步骤留给 `05_evaluation`。

# %%
"""NASDAQ-100 微观结构：标签构造。"""

import warnings
from datetime import date, datetime, time, timedelta

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.diagnostic.splitters.calendar import TradingCalendar
from ml4t.engineer.labeling import fixed_time_horizon_labels

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from data import load_nasdaq100_bars
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

warnings.filterwarnings("ignore")

CASE_STUDY_ID = "nasdaq100_microstructure"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 下方会读取这三个参数。`MAX_SYMBOLS` 会按随机种子确定性地截取候选范围子集，两个日期参数则会截短历史数据。
# 任一参数都会缩短运行时间，但代价是面板更稀疏：G 节的秩相关需要每个决策分钟都有宽横截面，D 节的边界画像需要完整交易时段。

# %% tags=["parameters"]
MAX_SYMBOLS = 0
START_DATE = "2020-01-01"
END_DATE = "2021-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 标签定义所需的一切都在 `config/setup.yaml` 中声明，并在此处绑定。若在代码单元中手工输入期限或边界，就会与流程其余部分
# 从文件读取的值形成第二份副本；任一处首次修改时，两份值就可能不一致。
#
# `resolve_label_horizon` 以时长（如 `15min`）而不是行数返回每个标签的结果期限；本笔记本其余部分也保持这种表示方式。
# 方向标签的平坦区间宽度取自成本模型声明的摩擦下限：小于该值的变动不足以支付自身价差。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())


def declared_horizon(label: str) -> timedelta:
    """`setup.yaml` 为 *label* 声明的结果期限，以持续时间表示。"""
    spec = resolve_label_horizon(CASE_STUDY_ID, label, setup)
    return timedelta(minutes=int(spec.removesuffix("min")))


# %%
PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *setup["labels"].get("variants", [])]
RETURN_LABELS = [n for n in LABEL_NAMES if n.startswith("fwd_ret")]
DIRECTION_LABEL = next(n for n in LABEL_NAMES if n.startswith("fwd_dir"))
HORIZONS = {name: declared_horizon(name) for name in LABEL_NAMES}
PRIMARY_HORIZON = HORIZONS[PRIMARY_LABEL]
FLAT_BAND = setup["costs"]["friction_floor_bps"] / 10_000
CALENDAR = setup["evaluation"]["calendar"]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
HOLDOUT_TS = datetime.combine(HOLDOUT_START, time())
UNIVERSE = sorted(setup["universe"]["symbols"])
GROUP_COLS = ["symbol", "session_date"]
PALETTE = dict(zip(RETURN_LABELS, (COLORS["blue"], COLORS["amber"], COLORS["copper"])))

print(f"Labels {LABEL_NAMES}, primary {PRIMARY_LABEL}, flat band {FLAT_BAND:.2%}")
print(f"Universe: the {len(UNIVERSE)} names `setup.yaml` declares")
print(f"Sessions come from the {CALENDAR} calendar; holdout opens {HOLDOUT_START}")
print("Each label is sealed on its own endpoint, not on the bar it was observed from")

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 本研究假设，最近几分钟的订单流能够说明 NASDAQ-100 成分股在接下来几分钟的交易价格，并且这项信息可能小到会被交易成本吞噬。
# 因此，标签必须是日内交易者实际能够获得的收益，在两个可交易价格之间测量，并如实体现从观察到信号到成交之间的延迟。
#
# 决策频率取自 `setup.yaml`：一根 bar 收盘后，该收盘价是最后可观察到的信息，持仓从下一根 bar 开始。
# 三个期限中，主期限居中：足够长，使价格变动可能超过价差；又足够短，能留在同一交易时段和微观结构特征所描述的状态区间内。
# 快速和慢速变体分别将同一问题应用于三分之一和四倍长的期限，用于考察信息相对于交易成本的衰减速度。
# 方向变体将主标签离散化，使同一假设也可以作为分类任务提出。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 构造标签前的准备
#
# 在前向窗口有意义之前，价格序列必须满足三个条件。
#
# **价格应反映市场所处水平，而不是恰好由哪一侧成交。** 买卖双方依次成交时，成交价会在 bid 和 ask 之间交替，因此用两次成交价计算收益
# 会带入与信息无关的反弹效应（Hasbrouck，2007）。收盘时 NBBO 报价的中点可以消除这种反弹。但中点本身并非实际成交价——市价单成交时会跨越至 bid 或 ask——
# 因此由它构造的是中点价收益，而跨越价差的成本会在 E 节中另行扣除，成本取自同一报价的一半价差。
#
# **窗口必须位于一个交易时段内，并且该时段必须由交易所日程确定。** 隔夜间隔不是日内变动，因此 `session_date` 与 `symbol` 一同构成实体键，
# 标签不能跨越其中任何一项。这里只使用常规交易时段：盘前和盘后盘口过薄，报价所描述的是另一个市场状态。
#
# 由于供应商会为每个日期输出同样填充后的网格，不能直接按时钟确定交易时段何时结束。下方列出的半日交易时段虽然提前收盘，数据仍会延续到常规时刻，
# 报价则沿用收盘前的价格。保留这些 bar 会造成两个问题，且只有第一个显而易见：填充 bar 自身会生成标签；另一个问题——任何后续筛选都无法消除——是收盘前最后
# `horizon` 分钟内的真实 bar 会从收盘后的报价取得**出场**价格。没有任何交易能按该价格平仓，因此相应收益不可能实际获得。交易时段边界必须来自交易所日历，
# 并在构造任何标签前应用。
#
# **构造标签前不应用资格筛选。** 一旦从序列内部删除行，行偏移计算的就会是剩余行而不是 bar 数，窗口会静默跨过被删内容；D 节正是用于捕获这一错误。
# `setup.yaml` 声明的成本可行候选范围会在回测阶段应用，而不是在此处应用。
#
# 微观结构 schema 有 60 列，此处只读取其中四列。标签需要买卖两侧报价和实体键；在扫描时就投影到这些列，可使全候选范围的运行占用控制在数 GB 左右，
# 而不是读取完整 schema 时的 28 GB。

# %%
_exchange = TradingCalendar(CALENDAR).calendar
_schedule = _exchange.schedule(start_date=START_DATE, end_date=END_DATE).apply(
    lambda col: col.dt.tz_convert(_exchange.tz).dt.tz_localize(None)
)
sessions = pl.DataFrame(
    {
        "session_date": [stamp.date() for stamp in _schedule.index],
        "session_open": _schedule["market_open"].to_list(),
        "session_close": _schedule["market_close"].to_list(),
    }
)
_scheduled = sessions["session_close"] - sessions["session_open"]
N_EARLY = int((_scheduled < _scheduled.max()).sum())
_lengths = ", ".join(sorted({str(length) for length in _scheduled}))
print(f"{sessions.height} {CALENDAR} sessions of length {_lengths}, {N_EARLY} closing early")

# %%
_clock = pl.col("timestamp").dt.time()
_widest = (sessions["session_open"].dt.time().min(), sessions["session_close"].dt.time().max())
_bid, _ask = pl.col("close_bid_price"), pl.col("close_ask_price")

padded = (
    load_nasdaq100_bars(
        start_date=START_DATE,
        end_date=END_DATE,
        include_microstructure=True,
        max_symbols=MAX_SYMBOLS,
        symbols=UNIVERSE,
        lazy=True,
    )
    .select(["timestamp", "symbol", "close_bid_price", "close_ask_price", "vwap"])
    .filter((_clock >= _widest[0]) & (_clock < _widest[1]))
    .with_columns(
        ((_bid + _ask) / 2).alias("mid_close"),
        ((_ask - _bid) / (_bid + _ask)).alias("half_spread"),
        pl.col("timestamp").dt.date().alias("session_date"),
    )
    .collect()
)
bars = (
    padded.join(sessions, on="session_date", how="inner")
    .filter(pl.col("timestamp").is_between(pl.col("session_open"), pl.col("session_close"), "left"))
    .drop(["session_open", "session_close"])
)
quoted = bars.filter(pl.col("mid_close") > 0).sort([*GROUP_COLS, "timestamp"])

# %%
print(
    f"{padded.height:,} bars inside the widest scheduled window, {padded['symbol'].n_unique()} symbols"
)
print(f"{padded.height - bars.height:,} dropped past the scheduled close on {N_EARLY} early closes")
print(f"{bars.height - quoted.height:,} dropped for a missing or non-positive quote midpoint")
print(f"{quoted.height:,} quoted bars over {quoted['session_date'].n_unique():,} sessions")

# %% [markdown]
# 期限以分钟声明，并应用于 bar 数据框，因此只有先知道 bar 间隔，才能将两者换算。只有在一分钟网格上偏移 15 行才代表 15 分钟收益；
# 加载器返回原始分区，并不保证其为一分钟网格。因此要先测量间隔、要求每个交易时段内网格均匀，并要求每个期限都能整除为 bar 数，
# 且至少包含两根 bar，确保入场 bar 与出场 bar 不同。
#
# 网格均匀这一条件并不像听起来那么充分，也不能替代上方的交易时段边界检查：填充后的网格仍然完全均匀，
# 因此即使提前收盘日的填充数据没有删除，此断言也会通过。删除填充行依赖交易日程；此处只检查间隔。

# %%
_gap = pl.col("timestamp") - pl.col("timestamp").shift(1).over(GROUP_COLS)
spacing = quoted.select(_gap.drop_nulls().unique().alias("gap"))["gap"].to_list()
assert len(spacing) == 1, f"the intraday grid is not uniform: spacings {sorted(spacing)}"
BAR = spacing[0]
HORIZON_BARS = {name: horizon // BAR for name, horizon in HORIZONS.items()}
# 读取出场端的 bar：期限加上入场已经占用的一根 bar。需要使用端点时，将该位置命名，而不是直接写成 `+ 1`，
    # 因为后续读者若只相信标签名称，最容易漏掉的恰恰是这个 `+ 1`；而且只按期限计算清除间隔，会让最后一根训练 bar 落入第一个留出标签。
LABEL_HORIZON_END_BARS = {name: bars + 1 for name, bars in HORIZON_BARS.items()}
for name, horizon in HORIZONS.items():
    assert horizon % BAR == timedelta(0), f"{name}: {horizon} is not a whole number of {BAR} bars"
    assert HORIZON_BARS[name] >= 2, (
        f"{name}: a {horizon} horizon is {HORIZON_BARS[name]} bar on a {BAR} grid, so the "
        f"entry bar and the exit bar are the same bar and the label cannot be formed"
    )

print(f"Bar spacing {BAR}, uniform within every session; horizons in bars {HORIZON_BARS}")

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构造
#
# 三个期限统一使用同一个执行约定：
#
# $$r^{(H)}_{s,t} = \frac{V_{s,t+B+H}}{V_{s,t+B}} - 1$$
#
# 其中，$V$ 表示 symbol $s$ 在一根 bar 内的成交量加权成交价，$B$ 表示一根 bar，$H$ 表示声明的期限。决策在 $t$ 收盘时作出，
# 最早可执行的 bar 是紧随其后的下一根 bar；持仓从该次成交开始，持有 $H$ 后在下一次成交退出。因此，入场到出场的间隔恰为 $H$，
# 一次决策的出场也正是下一次决策的入场。
#
# **两个端点都采用实际发生过成交的价格，这就是本次改动。** 本笔记本早期版本在两端都使用报价中点，测量的是市场变动幅度，而不是交易实际可实现的收益；
# 同时回测按十五分钟时钟成交，因此标签预测的区间与策略持有区间完全不重叠。它之所以通过了审查，是因为两个区间都长十五分钟，且没有打印信息将它们区分开。
#
# VWAP 不是任何单笔订单都能保证获得的成交价，也并非没有价差成本：它是该分钟内成交量实际发生的价格，平均而言处于报价价差之内，并反映哪一侧更主动。
# 它不是中点价，因此价差不再是标签之外未计价的额外成本——价差的一部分已经包含在两个成交价中。成本阶段会明确采用两种执行成本情景：
# 固定基点数假设，以及当时的半价差，并报告两者差异，而不是从中选一个。下方 G 节仍会将中位往返成本与标签分布对照；
# 按照这一约定，该图表示实际价格变动与一轮往返交易跨越的价差相比如何，而不再表示标签忽略了一项成本。
#
# **某一分钟没有成交，就没有 VWAP，也就没有成交和标签。** 这不是应该填补的缺口：在 bar $t$ 收盘时，无法知道 $t+B$ 是否会有成交；
# 若用中点价替代或沿用上次成交价，就会把决策时尚不可得的信息写入标签。因此，这种情况下对应记录的入场和出场两端都会为空。
# 在交易时段内，此做法会使测试夹具中 0.0211%、生产数据中 0.2384% 的原本可用 bar 被剔除；盘前和盘后交易时段的缺失率高一个数量级，
# 而本笔记本已将其排除。
#
# 四个标签都按数据原有的**分钟**网格计算，区别仅在期限：5 分钟、15 分钟、60 分钟，以及由 15 分钟收益离散化得到的方向标签。
# 因此 $B$ 为 1 分钟，只有在分钟网格完整时，$H$ 分钟期限才对应 $H$ 行偏移；上节会测量网格完整性，D 节会断言该条件。
# 第 16 章在比标签更粗的调度上调仓。第 16 章现已每十五分钟决策一次，并在决策后的下一分钟成交，与本节执行约定相同；
# 两者一致正是要点，这一点会通过测试断言，而不是在此假设。
#
# 入场价是下一根 bar 的 VWAP；上方已断言网格均匀，因此它恰好比决策时点晚一根 bar，即一个 bar 的时钟时间。两种情况没有入场价，
# 因而也没有标签：交易时段最后一根 bar 没有下一根 bar；后一根 bar 没有成交的 bar 则没有可用于成交的成交量加权价格。出场端按**时间**而非行数确定：
# 库会查找入场后恰好经过 $H$ 的 bar；若该 bar 缺失，就将结果置空并把标签设为 null，而不是让行偏移越过空洞，
# 以较短标签名返回一个更长的窗口。将入场价物化为单独一列，才能让库表达这一约定——分母使用 $t$ 时的价格，
# 因此将序列向前移一根 bar，就把“晚一根 bar 入场”转换为“从此处开始计算”。

# %%
priced = quoted.with_columns(
    pl.col("vwap").shift(-1).over(GROUP_COLS).alias("entry_vwap")
).drop_nulls("entry_vwap")

# %%
for name in RETURN_LABELS:
    # 使用声明的完整期限，而不是期限减去一根 bar。旧版本减去一根的唯一原因，是库用 t 时点的价格作分母，
    # 因此将 entry 向后移一根 bar 后，已经在区间中消耗了一根 bar；于是看到 `HORIZONS - BAR` 的读者会把
    # 一个十四分钟标签误以为是十五分钟。这个不一致就这样隐蔽了几个月。在当前约定下，入场成交到出场成交的跨度
    # *就是*完整期限，因此这里使用原值。
    held = f"{HORIZONS[name] // timedelta(minutes=1)}m"
    priced = fixed_time_horizon_labels(
        priced,
        horizon=held,
        method="returns",
        price_col="entry_vwap",
        group_col=GROUP_COLS,
        timestamp_col="timestamp",
        tolerance="0s",
    ).rename({f"label_return_{held}": name})

print(f"Constructed {', '.join(RETURN_LABELS)} on {priced.height:,} bars with a fillable entry")

# %% [markdown]
# 方向标签将主收益离散化为零附近的一个区间：小于摩擦成本下限的变动标记为 flat，因为它不足以支付自身价差。
# 库里的二分类方法无法表达这个区间——它以零为界，只判断价格是否发生变动——因此该区间在本笔记本中定义。
#
# 该标签通过算术运算构造，而不是使用 `when`/`otherwise` 链，因为算术会传播 null，而这种链不会：Polars 中与 null 的比较不为 true，
# 因此未加保护的 `otherwise` 会在每个没有前向窗口的行上触发，并将其标为 "down"。此处的区间外判断会在收益为 null 的位置得到 null，
# 再乘以符号后仍会传播该 null。

# %%
_outside = (pl.col(PRIMARY_LABEL).abs() > FLAT_BAND).cast(pl.Int8)
_direction = (_outside * pl.col(PRIMARY_LABEL).sign()).cast(pl.Int8)
_position = pl.int_range(pl.len()).over(GROUP_COLS)

labels_df = (
    quoted.join(
        priced.select(["symbol", "timestamp", *RETURN_LABELS]),
        on=["symbol", "timestamp"],
        how="left",
    )
    .with_columns(_direction.alias(DIRECTION_LABEL))
    .with_columns(
        (pl.len().over(GROUP_COLS) - 1 - _position).alias("from_end"),
        _position.alias("bar_in_session"),
        # 使用 t+H+1，而不是 t+H：标签读取的报价比其名称所示期限多一根 bar；所有依据此列计算的间隔都必须涵盖这根 bar。
        pl.col("timestamp")
        .shift(-LABEL_HORIZON_END_BARS[PRIMARY_LABEL])
        .over(GROUP_COLS)
        .alias("_label_end"),
    )
)

# %%
MARKET_DATA_DIGEST = value_digest(quoted, ["symbol", "timestamp", "mid_close"])
print(f"market_data digest: {MARKET_DATA_DIGEST}")

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 行偏移总会返回某个值；关键在于该值是否确实代表标签所声称的量。下方每项性质若不满足都会静默失效，却留下看似合理的数值，
# 因此每项都通过断言检查，而不只作文字说明。
#
# 第二项性质正是当前构造与其替代的行偏移方法之间的区别。每个带标签的窗口都必须在时钟时间上恰好跨越声明的期限，
# 而不能只要求 bar 数碰巧相同；若网格实际上比表面看起来更稀疏或有更多缺口，此处会报错，而不会把更长的收益冠以较短的名称发布。
#
# 第三项检查会捕获被较长标签的 null 集合掩盖的短标签缺失。每个交易时段的尾部按自身期限**再加一根 bar**排除：多出的一根用于入场，
# 因为交易时段最后一根 bar 之后没有下一根 bar 可供成交。其他每个缺失标签都必须有明确原因。旧的中点价构造没有其他缺失原因：
# 每根 bar 都有中点价，因此精确计数就是全部检查内容。VWAP 不同；若某分钟没有成交，就没有成交量加权价格，因此会同时删除以该 bar 入场和以该 bar 出场的标签，
# 无论它出现在交易时段的哪个位置。
#
# 因此，检查要求尾部以外的每个未标记行至少有一条 null 腿，而不是要求此类行不存在。这是更强的断言：若某个标签受另一个标签的 null 影响，
# 总数碰巧一致时，精确计数仍可能通过；而逐行检查会要求解释每个缺失原因。

# %%
for name, h_bars in ((n, HORIZON_BARS[n]) for n in RETURN_LABELS):
    span = pl.col("timestamp").shift(-h_bars).over(GROUP_COLS) - pl.col("timestamp")
    checked = labels_df.with_columns(span.alias("_span"))
    tail = checked.filter(pl.col("from_end") <= h_bars)
    labelled = checked.drop_nulls(name)
    # 1. 不完整的前向窗口应为 null，而不应是一个数值。
    assert tail[name].null_count() == tail.height, name
    # 2. 每个带标签窗口按时钟时间恰好跨越声明的期限。
    assert labelled.filter(pl.col("_span") != HORIZONS[name]).height == 0, name
    # 3. 除尾部外，只有入场腿或出场腿未成交时，行才没有标签。标签不得跨越交易时段边界，也不得受其他标签的 null 值筛选。
    exit_vwap = pl.col("vwap").shift(-LABEL_HORIZON_END_BARS[name]).over(GROUP_COLS)
    unexplained = (
        checked.with_columns(pl.col("vwap").shift(-1).over(GROUP_COLS).alias("_entry"))
        .with_columns(exit_vwap.alias("_exit"))
        .filter(
            pl.col("from_end").gt(h_bars)
            & pl.col(name).is_null()
            & pl.col("_entry").is_not_null()
            & pl.col("_exit").is_not_null()
        )
    )
    assert unexplained.height == 0, (
        f"{name}: {unexplained.height:,} rows carry no label with both legs quoted"
    )
    untraded = checked.filter(pl.col("from_end").gt(h_bars) & pl.col(name).is_null()).height
    print(
        f"{name}: {labelled.height:,} labelled, every window exactly {HORIZONS[name]}; "
        f"{untraded:,} in-session bars dropped for an untraded leg"
    )

# %%
# 4. 不应根据 null 收益构造离散标签。
_unlabelled = labels_df.filter(pl.col(PRIMARY_LABEL).is_null())[DIRECTION_LABEL]
assert _unlabelled.null_count() == _unlabelled.len()
print(f"{DIRECTION_LABEL}: null on all {_unlabelled.len():,} bars where {PRIMARY_LABEL} is null")

# %% [markdown]
# 下方位置 0 表示每个交易时段的最后一根 bar。每个标签的非 null 比例必须恰好在最后 `horizon` 个位置内降至零，并在其外保持平坦；
# 三条曲线也必须在三个不同位置下降。有效行的单一计数无法显示此处要捕获的两种错误：将尾部伪造为非 null，或让短标签沿用较长标签的 null 集合，
# 从而使 5 分钟曲线与 15 分钟曲线完全重合。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZON_BARS.values()) + 2)
    .group_by("from_end")
    .agg([pl.col(name).is_not_null().mean().alias(name) for name in RETURN_LABELS])
    .sort("from_end")
)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in PALETTE.items():
    ax.plot(profile["from_end"], profile[name], ds="steps-mid", lw=1.8, c=colour, label=name)
    ax.axvline(HORIZON_BARS[name] + 0.5, color=colour, linestyle=":", lw=1)
ax.set_xlabel("Bars from the end of the session")
ax.set_ylabel("Share of bars carrying a label")
sub = "Dotted lines mark each horizon; curves lying on top of each other mean one masked another"
add_message_title(ax, "Each horizon nulls its own tail of the session and no other", sub)
ax.legend(loc="center right", frameon=False)
show_with_alt(fig, "Non-null label rate by bar position from the end of each trading session.")

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布与基准率
#
# 标签的尺度是什么？它在整个面板和不同时间段中是否含义一致？从此处到 G 节的所有计算都只使用开发窗口，
# 并按标签的**结果端点**封存，而不是按观察到它的 bar：在留出期前不久作出的决策，其结果仍可能在留出期内实现，
# 因此按观测时间筛选看似已封存，实际却没有。标签文件保留所有行，因为封存规则约束的是本笔记本可查看的数据，
# 而不是文件写出哪些行。
#
# 每个标签都按自身结果端点封存，因为不同期限的结果不会同时实现：从同一根 bar 开始的 60 分钟窗口，
# 在 15 分钟窗口结束后仍会持续 45 分钟；若三个标签共用同一个边界，期限最长的标签就会延伸到留出期更深处。
# symbol-session 作为单一 `entity` 键保留，因为标签不能跨越该实体，且 F 节会在实体内部计算重叠。


# %%
_entity = (pl.col("symbol") + "|" + pl.col("session_date").cast(pl.Utf8)).alias("entity")
dev = {
    name: labels_df.with_columns(
        pl.col("timestamp")
        .shift(-LABEL_HORIZON_END_BARS[name])
        .over(GROUP_COLS)
        .alias("_label_end"),
        _entity,
    )
    .filter(pl.col("_label_end") < HOLDOUT_TS)
    .drop_nulls(name)
    .select(["timestamp", "symbol", "half_spread", "entity", "bar_in_session", name])
    for name in LABEL_NAMES
}
for name in LABEL_NAMES:
    print(f"{name}: {dev[name].height:,} development rows through {dev[name]['timestamp'].max()}")

# %% [markdown]
# 三个期限都放在同一坐标轴上，使用相同分箱和对数计数轴。这里比较的是分布形状，而不是宽度：期限越长，累积方差越大；
# 如果三个标签是同一过程在不同时长上的观测，那么分布主体的宽度应与期限平方根成比例增加，同时尾部始终较厚。
# 坐标轴以零为中心，并窄于所有标签的取值范围，因此落在轴外的行会在下方计数，而不在图中绘出。

# %%
bins = np.linspace(-0.02, 0.02, 161)
primary_std = dev[PRIMARY_LABEL][PRIMARY_LABEL].std()
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in PALETTE.items():
    series = dev[name][name]
    tag = f"{name}, std {series.std():.5f}"
    ax.hist(series.to_numpy(), bins=bins, histtype="step", lw=1.8, color=colour, label=tag)
ax.set_yscale("log")
ax.set_xlabel("Forward midprice return from the entry bar")
ax.set_ylabel("Bars per bin, log scale")
sub = "Identical bins on the development window; rows beyond the axis are counted below"
add_message_title(ax, "Each horizon widens the label while its tails stay far from normal", sub)
ax.legend(loc="lower center", frameon=False)
show_with_alt(fig, "Histograms of the three labels on identical bins, log count axis.")

# %%
for name in RETURN_LABELS:
    series = dev[name][name]
    out = series.filter((series < bins[0]) | (series > bins[-1])).len()
    root_h = np.sqrt(HORIZONS[name] / PRIMARY_HORIZON)
    print(
        f"{name}: std {series.std():.6f}, kurtosis {series.kurtosis():.1f}, "
        f"{series.std() / primary_std:.2f}x the primary label against {root_h:.2f} under "
        f"square-root-of-horizon scaling, {out:,} beyond the axis"
    )

# %% [markdown]
# 标签表示交易在扣除成本前的收益，价差则是交易成本的主要部分。两者单位相同，应放在同一坐标轴上比较：
# 曲线表示各期限绝对价格变动的分布，竖线表示同一组 bar 上一次**往返交易**跨越的价差——即半价差的两倍，因为持仓既要开仓，也要平仓。
#
# 这个比较不是本案例研究的最终答案，却说明了为何值得运行本案例研究。价格变动大于价差，是该期限具备可交易性的必要条件，
# 却远非充分条件：策略收益是价格变动幅度乘以方向判断正确的频率，G 节会测量此处可利用的这部分空间有多小。

# %%
round_trip = 2 * dev[PRIMARY_LABEL]["half_spread"].median() * 10_000
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in PALETTE.items():
    moves = (dev[name][name].abs() * 10_000).sort().to_numpy()
    ax.plot(moves, np.arange(1, len(moves) + 1) / len(moves), lw=1.8, color=colour, label=name)
ax.axvline(round_trip, color=COLORS["neutral"], ls="--", lw=1.2, label="median round trip")
ax.set_xscale("log")
ax.set_xlim(0.1, 1000)  # 低于 0.1 bps 的变动属于陈旧报价，而非真实变动
ax.set_xlabel("Absolute forward move, basis points, log scale")
ax.set_ylabel("Share of bars at or below")
sub = "Absolute label against twice the median half-spread, development window"
add_message_title(ax, "The spread costs the same at every horizon while the move grows", sub)
ax.legend(loc="upper left", frameon=False)
show_with_alt(fig, "Empirical CDF of absolute moves per horizon against the median round trip.")

# %%
for name in RETURN_LABELS:
    frame, moved = dev[name], dev[name][name].abs()
    clears = (moved > 2 * frame["half_spread"]).mean()
    print(
        f"{name}: median absolute move {moved.median() * 10_000:.2f}bps against a "
        f"{2 * frame['half_spread'].median() * 10_000:.2f}bps round trip, {clears:.1%} clears it"
    )

# %% [markdown]
# 第 7.2 节要求跟踪基准率随时间的变化。方向标签可以回答这个问题：它的三个类别按固定区间划分，因此各类别比例可以变化；
# 若分类器在一个状态下训练、在另一个状态下评分，只有当类别比例变化不大时，两者才可比较。平坦类尤其值得关注——
# 它表示交易时段中没有足够价格变动、值得为交易支付成本的时间占比。

# %%
monthly = (
    dev[DIRECTION_LABEL]
    .with_columns(pl.col("timestamp").dt.truncate("1mo").alias("month"))
    .group_by("month")
    .agg([(pl.col(DIRECTION_LABEL) == k).mean().alias(str(k)) for k in (-1, 0, 1)])
    .sort("month")
)

# %%
classes = {"0": "flat", "1": "up", "-1": "down"}
shades = (COLORS["neutral"], COLORS["blue"], COLORS["copper"])
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
for (key, tag), colour in zip(classes.items(), shades):
    ax.plot(monthly["month"], monthly[key], lw=1.8, color=colour, label=tag)
ax.set_ylim(0, 1)
ax.set_xticks(monthly["month"].to_list()[::4])
ax.set_xlabel("Month")
ax.set_ylabel("Share of labelled bars")
sub = f"Class shares of {DIRECTION_LABEL} by month, development window"
add_message_title(ax, "Up and down stay balanced; the flat share does not hold still", sub)
ax.legend(loc="upper right", frameon=False)
show_with_alt(
    fig, "Monthly class shares of the ternary direction label across the development window."
)

for key, tag in classes.items():
    lo, hi = monthly[key].min(), monthly[key].max()
    share = (dev[DIRECTION_LABEL][DIRECTION_LABEL] == int(key)).mean()
    print(f"{tag}: {share:.3f} of labelled bars, ranging {lo:.3f} to {hi:.3f} across months")

# %% [markdown] tags=["results"]
# 在开发窗口内，主标签的标准差为 0.004139；5 分钟标签为 0.002315，60 分钟标签为 0.007887，分别是主标签的 0.56 倍和 1.91 倍。
# 按期限平方根缩放，预期比率应为 0.58 倍和 2.00 倍，因此短期限符合该规律，长期限略低于预期。三个标签的分布都远非正态：
# 峰度从 60 分钟标签的 85.4 到 5 分钟标签的 1135.3 不等，期限越短，方差越集中在罕见 bar 上。
#
# 与成本相比，绝对价格变动的中位数在 5、15、60 分钟分别为 8.77、16.39、32.84 bps；同一批 bar 的往返成本中位数分别为 4.94、4.99、5.22 bps。
# 期限每延长一个级别，变动幅度大约翻倍，而价差几乎不变。变动超过该往返成本的 bar 占比从 65.5% 增至 79.5%，再到 89.0%。
# 以 5 bps 摩擦下限切分后，方向标签中上涨、下跌、平坦三类比例分别为 0.415、0.405、0.180；按月看，上涨比例在 0.372–0.471 之间，
# 下跌比例在 0.360–0.468 之间，平坦类比例则在 0.061–0.268 之间。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 重叠与有效样本量
#
# 每根 bar 都采样一个多 bar 标签，会使相邻行共享大部分前向窗口，因此行数会高估证据量。这里用两种不同单位的量来衡量重叠：
# 重叠衰减的速度，以及计入重叠后这些行相当于多少有效观测。两者都按交易时段内的 bar 位置计数，即期限换算所用的网格；
# 两者都将 symbol-session 视为实体，因为一个窗口不可能与隔夜间隔另一侧的窗口同时存在。
#
# 标签覆盖的是收益区间，且恰好覆盖其期限对应的 bar 数：决策后的下一根 bar 入场，H 根 bar 后退出，两端价格之间包含 H 次价格变动。
# 因此相邻行共享其中除一个以外的所有区间，重叠衰减曲线会随滞后阶每增加一而线性下降。相隔 `lag` 根 bar 的两行共享 `H - lag` 个区间，
# 所以仍有重叠的最后一个滞后阶是 `H - 1`，首次完全无重叠的滞后阶是 `H`，虚线就画在这两个位置。
# 最长标签的自相关到达零后并不会停止，而会继续变负；这是交易时段的性质，不是标签本身造成的——一小时窗口是一个交易日的五分之一，
# 每个交易时段内可用的独立窗口很少，对如此少的窗口按交易时段均值去中心化，会迫使长滞后处的相关性变为负值。

# %%
max_lag = max(HORIZON_BARS[name] for name in RETURN_LABELS) + 4
acf = {
    name: panel_autocorrelation(
        dev[name], name, max_lag=max_lag, bar_col="bar_in_session", entity_col="entity"
    )
    for name in RETURN_LABELS
}

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
lags = np.arange(1, max_lag + 1)
for name, colour in PALETTE.items():
    ax.plot(lags, acf[name], lw=1.8, color=colour, label=name)
    ax.axvline(HORIZON_BARS[name], color=colour, linestyle=":", lw=1.2)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
ax.set_xlabel("Lag in bars")
ax.set_ylabel("Panel autocorrelation")
sub = "Dotted lines mark the first lag sharing no interval; pooled across symbol-sessions"
add_message_title(ax, "Overlap decays linearly with lag at every horizon", sub)
ax.legend(loc="upper right", frameon=False)
show_with_alt(fig, "Panel autocorrelation of each forward-return label against lag in bars.")

# %%
for name in RETURN_LABELS:
    spans = HORIZON_BARS[name]
    n_rows, n_eff = effective_sample_size(
        dev[name], horizon=spans, bar_col="bar_in_session", entity_col="entity"
    )
    print(
        f"{name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f} against "
        f"{1 / spans:.4f} for {spans} intervals overlapping fully; autocorrelation "
        f"{acf[name][0]:.3f} at lag one, {acf[name][spans - 2]:.3f} at lag {spans - 1} "
        f"where one interval is still shared, and {acf[name][spans - 1]:.3f} at lag {spans} "
        f"where none is"
    )

# %% [markdown] tags=["results"]
# 主标签在开发窗口有 14,474,850 行，对应 1,069,852 个有效观测；其比率为 0.0739，而 14 个完全重叠区间对应 0.0714。
# 5 分钟标签有 14,861,830 行、3,744,481 个有效观测，比率为 0.2520，对照值为 0.2500；60 分钟标签有 12,733,440 行、
# 253,863 个有效观测，比率为 0.0199，对照值为 0.0169。三个比率都高于参考值，因为交易时段结束会提前截断重叠；期限最长的标签
# 高得最多，因为相对于窗口长度，交易时段结束对它的影响更频繁。1400 万行约等于 100 万个有效观测：行数大约按每个标签覆盖的区间数
# 高估了证据量。
#
# 主标签自相关从滞后 1 阶的 0.923 降至滞后 13 阶的 0.032（仍有共享区间的最后一阶），并在滞后 14 阶（首次无共享区间）降至 -0.040；
# 快速标签则从 0.748 降至滞后 3 阶的 0.233，并在滞后 4 阶为 -0.020。60 分钟标签在滞后 58 阶为 -0.198，滞后 59 阶为 -0.218，
# 并在约滞后 50 阶时穿过零点，而不是在自身窗口边界才穿过零点。每个交易时段只有少数几个小时级窗口；用如此少的窗口各自减去本时段均值，
# 会迫使剩余部分在长滞后处呈负相关。折所需的清除间隔由前向窗口本身决定，而不是由这些计数决定。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基线下限
#
# 在封存的开发窗口内，以主标签为目标测试一个信号，不做特征工程：计算与标签相同前瞻跨度的过去收益。如果最近十五分钟的订单流包含下一十五分钟的信息，
# 最简单的表现形式就是价格延续或反转；第 8 章的特征必须超越这一基准，才有理由纳入模型。
#
# 信息系数是在每个决策分钟内，对有报价的 symbol 计算横截面秩相关，再对所有分钟取平均；排序模型正是按这个量评分。
# 最小横截面宽度设置为中位数的一半，而不是固定数量，因此换用不同规模的候选范围时，这一阈值仍具有相同含义。
#
# 标准误采用异方差与自相关稳健（HAC）估计：根据相邻观测之间的重复程度扩大误差范围，而不假设它们是独立抽样。
# 这一点在此很重要，因为主标签跨度为 14 个一分钟收益区间，相邻决策分钟共享其中 13 个；朴素统计量会把每分钟都算作新证据，
# 尽管对应结果几乎相同。打印朴素统计量是为了与调整后统计量对照；二者差距就是误差的大小。

# %%
_h = HORIZON_BARS[PRIMARY_LABEL]
_trailing = pl.col("mid_close") / pl.col("mid_close").shift(_h).over(GROUP_COLS) - 1
baseline = (
    labels_df.with_columns(
        _trailing.alias("trailing_return"),
        pl.col("timestamp").shift(-_h).over(GROUP_COLS).alias("_label_end"),
    )
    .filter(pl.col("_label_end") < HOLDOUT_TS)
    .drop_nulls([PRIMARY_LABEL, "trailing_return"])
)
min_obs = int(baseline.group_by("timestamp").len()["len"].median() // 2)

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="trailing_return",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # 时间顺序若被打乱，HAC 自协方差就失去意义
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=_h)

# %%
print(f"Baseline: trailing {PRIMARY_HORIZON} return against {PRIMARY_LABEL}")
print(f"  {baseline.height:,} rows, minimum cross-section {min_obs} symbols")
print(
    f"  decision minutes scored {stats['n_periods']:,}, mean IC {stats['mean_ic']:.5f}, "
    f"HAC t {stats['t_stat']:.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# 过去 15 分钟收益相对于主标签的平均信息系数为 -0.00781，样本覆盖 13,894,380 行中的 135,360 个有效决策分钟，
# 每个横截面至少有 51 个 symbol。系数为负，说明在该候选范围内，最近的价格变动往往会部分反转，而不是延续。
#
# Newey-West 规则选择 19 个 Bartlett 滞后阶，调整后 t 统计量为 -5.91，朴素值为 -16.47；计入重叠后，表面证据减少近三分之二，
# 但剩余结果仍显著偏离零，p 值为 3.5e-09。这就是基线下限：若某特征对横截面的排序不优于最近一刻钟的价格变动，它就没有带来增量信息。
# 这只是排序能力的下限，不是盈利下限；该系数量级远小于 E 节测得的往返成本，这正是本案例研究后续要分析的矛盾。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 工件与审计记录
#
# 每个标签文件旁都会写入一个摘要侧车文件，记录标签值内容摘要、行数、键列、生成该文件的笔记本，以及所依据价格数据的摘要。
# 最后一项将标签与其数据版本绑定；若没有它，无法区分使用更新下载数据的重跑与使用当前数据的重跑。
#
# 每个文件都根据自身的 null 集合独立写出，因此三个期限的行数各不相同。模型训练折由
# `case_studies/utils/cv_window.py` 根据 `config/setup.yaml` 和此处写出的标签 Parquet 时间线逐标签推导；
# 因此，哪些行被写入文件，决定了折边界的位置。

# %%
readers = {PRIMARY_LABEL: "05_evaluation.py, and every modelling notebook from 06_linear on"}
for name in LABEL_NAMES:
    record = write_artifact(
        labels_df.select(["timestamp", "symbol", name]).drop_nulls(),
        LABELS_DIR / f"{name}.parquet",
        keys=["timestamp", "symbol"],
        written_by="02_labels",
        inputs={"market_data": MARKET_DATA_DIGEST},
    )
    print(f"{name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 第 7.2 节要求用该记录完整定义标签：每个标签一行，根据上方计算的值生成，而不是手工填写。

# %%
print("\nLabel audit record")
for name in LABEL_NAMES:
    horizon, h_bars = HORIZONS[name], HORIZON_BARS[name]
    series = dev[name][name]
    scale = (
        f"mean {series.mean():+.6f}, std {series.std():.6f}"
        if name in RETURN_LABELS
        else ", ".join(f"{k}: {(series == k).mean():.3f}" for k in (-1, 0, 1))
    )
    print(
        f"\n{name}\n  anchor       quote midpoint one bar after the decision bar"
        f"\n  horizon      {horizon}, which is {h_bars} bars on this grid"
        f"\n  resolution   fixed at t+{horizon}; the closing NBBO quote breaks the within-bar tie"
        f"\n  overlap      {h_bars - 2} of its {h_bars - 1} return intervals, with the next row"
        f"\n  base rate    {scale}"
        f"\n  consumed by  {readers.get(name, '05_evaluation.py, as a declared variant')}"
    )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **先将标签写成执行约定，再按时间确定出场。** 明确持仓在哪两个时点开仓和平仓——决策后一根 bar 入场，再经过完整期限出场——
#    就确定了数值的含义；按时间戳而不是行数查找出场，才能在缺失 bar 时保持该含义不变。
# 2. **将声明期限换算为 bar 数前，先测量 bar 网格。** 只有在一分钟网格上偏移 15 行才代表 15 分钟收益，而加载器返回原始分区并不保证这一点。
#    测量间隔，并要求期限能换算为整数个 bar，才能避免把换算当作假设。
# 3. **根据交易所日程确定交易时段结束时间，而不是根据数据。** 数据供应商可能会将每天填充到相同网格，使提前收盘后的 bar 仍均匀排列，
#    因此网格检查无法发现它们。影响并不只限于这些填充 bar：收盘前最后 `horizon` 根真实 bar 的出场价也会取自填充 bar。
#    构造前向窗口前，应按公布的交易日程确定交易时段边界。
# 4. **每个标签都从各自的 null 集合生成。** 若先按主标签删行再保存其他标签，较短期限会在交易时段末尾被静默截断；由于文件仍然很大，
#    行数看起来仍然合理。
# 5. **按标签的结果端点封存诊断。** 若留出期之前作出的决策，其结果在留出期内实现，该行就属于留出期；因此，可用边界应在留出边界基础上
#    减去标签期限，并按交易时段计算。
# 6. **前向窗口重叠时，行数会高估证据量。** 有效样本数会量化高估程度；HAC 标准误则防止重叠使 t 统计量膨胀——此处近三倍。
#
# **已知局限。** 中点价不是成交价：市价单需要跨越价差。E 节图中的往返成本是报价价差，而非实测执行成本——不包含佣金、市场冲击和排队位置，
# 因此只是交易成本的下限。它把决策 bar 报价的半价差翻倍为完整价差，而不是分别累加入场和出场时实际跨越的两个半价差；因此该往返成本按
# 决策时点定价，而不是按实际成交的两个时点定价。候选范围是 `setup.yaml` 声明的名单，归档数据具有时间点特征：股票仅在其为指数成分股的交易时段内有 bar，
# 因此 AAL 和 WLTW 于 2020 年 5 月退出指数时数据也随之停止，样本末尾的横截面比开头更窄。声明名单固定的是整个样本期的成员身份，而非每个交易时段都有数据。
# 平坦区间对所有 symbol 和所有市场状态都使用同一个常数，而其代表的价差并非如此。基线只使用一个信号和一个期限。
#
# **下一步：** `03_financial_features.py` 从同一批 bar 构造订单流、流动性和波动率特征；`05_evaluation.py` 将它们与此处的标签关联，
# 并逐个评估特征。
