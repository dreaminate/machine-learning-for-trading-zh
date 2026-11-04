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
# <a id="kalshi-prediction-markets-regulated-event-contracts"></a>
#
# # Kalshi 预测市场：受监管的事件合约
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.4 节（理解另类数据）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 如果约定事件发生，预测市场合约支付 1 美元；如果没有发生，则不支付。因此合约价格直接报价为概率，中间不需要模型：一份关于
# "the federal funds rate is above four and a quarter percent at the April 2027 meeting" 的合约若以 14 美分交易，就表示市场给出
# 14% 的概率，由投入资金承担风险的交易者共同定价。
#
# Kalshi 是美国商品期货交易委员会认定的首家此类交易所，因此它是合法交易场所，而非离岸平台；其数据也可用于机构研究流程。本
# Notebook 读取其中的美联储利率合约，修复低交易量数据源产生的摄取伪影，检查合约必须满足的套利关系，并衡量价格背后是否有
# 足够的交易活动来支持特征构建。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 将二元事件合约的价格解读为概率，并解析代码所对应的结算事件。
# - 识别前向填充数据源产生的摄取伪影并修复它们，同时避免在修复中引入未来信息。
# - 将同一事件不同阈值的合约视为一个概率分布，并检查该分布必须满足的单调性。
# - 衡量报价背后的交易活动，并区分实际变动的价格与向前承接的价格。
# - 构建利率敏感策略会使用的概率特征，并说明样本能够支持什么结论。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# ```bash
# python data/prediction_markets/download.py
# ```
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **上游**：`data/prediction_markets/download.py`
# - **相关内容**：[`13_polymarket_prediction_markets`](13_polymarket_prediction_markets.ipynb)（未受监管、交易量更高的替代平台）

# %%
"""Kalshi 预测市场：从受监管的二元事件合约构建概率指标。"""

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data.prediction_markets.loader import load_kalshi
from utils.paths import get_output_dir
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
MOMENTUM_DAYS = 5  # 衡量隐含概率变化的窗口
VOLATILITY_DAYS = 10  # 计算标准差和 z-score 所用的窗口
CONFIDENT_PROBABILITY = 0.2  # 合约概率距离 0 或 1 不超过此值时视为已确定

# %%
OUTPUT_DIR = get_output_dir(4, "kalshi")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="1-what-a-contract-is"></a>
#
# ## 1. 合约是什么
#
# Kalshi 合约的结算结果为 1 美元或零，因此价格介于两者之间，可解读为事件发生的概率。最小变动单位为 1 美分，对应的概率
# 分辨率为 1 个百分点。
#
# **该数据源记录的是买价，而非中间价或成交价。**下载器读取 `yes_bid`——当前有人愿意为 YES 方支付的最高价格——因此
# 下方所有价格都是市场观点的下界，低估幅度等于买卖价差。流动性好的合约价差约为 1 美分；这里的合约可能连续数日没有成交，
# 价差会大得多，而文件没有记录其具体大小。
#
# | 属性 | 内容 |
# |----------|-------|
# | 监管机构 | 美国商品期货交易委员会 |
# | 结算货币 | 美元 |
# | 持仓限额 | 每份合约 25,000 美元 |
# | 交易时段 | 全天连续交易 |
# | 最小变动单位 | 1 美分 |
#
# <a id="reading-a-ticker"></a>
#
# ### 解析代码
#
# `KXFED-27APR-T4.25` 包含三个信息：`KXFED` 表示联邦基金利率序列，`27APR` 表示 2027 年 4 月的联邦公开市场委员会会议，
# `T4.25` 表示阈值。若会议结束后利率**高于** 4.25%，该合约就会支付，因此其价格就是市场对这一结果的概率判断。
#
# 阈值使这组序列具有研究价值。一份合约给出一个概率；同一会议的一组阶梯阈值合约则能给出完整分布，第 4 部分会将其绘出。

# %% [markdown]
# <a id="2-the-data-and-how-much-trading-is-behind-it"></a>
#
# ## 2. 数据及其背后的交易量
#
# 首先要确认三个数：共有多少根 K 线，其中多少根记录了成交，又有多少根记录了价格变化。在这样年轻的市场中，这些数量相差
# 很大；后续分析都取决于统计量实际计算的是哪一个。

# %%
raw = load_kalshi()
print(f"Bars: {len(raw):,} across {raw['symbol'].n_unique()} contracts")
print(f"Dates: {raw['timestamp'].min()} to {raw['timestamp'].max()}")
print(f"Bars recording a trade: {int((raw['volume'] > 0).sum())}")
print(f"Contracts traded in the whole sample: {raw['volume'].sum():,.0f}")
raw.head(5)

# %% [markdown]
# 数百根 K 线中只有 5 根发生了成交，这一事实决定了本 Notebook 后续分析的解释方式。其他 K 线上的价格都是向前承接的报价，
# 这是一个真实价格——有人愿意按此交易——但并不代表发生了交易。

# %% [markdown]
# <a id="the-artifacts-a-carry-forward-feed-produces"></a>
#
# ### 前向填充数据源产生的伪影
#
# 低交易量会带来两个问题，计算任何指标前都必须先处理。
#
# 若最高价为正而价格字段恰好为零，这就是数据摄取伪影。有效合约的交易价格严格介于 0 和 1 之间；若收盘价接近 90 美分，
# 同一天就不可能真实成交为零。若不处理，一根这样的 K 线就会让价格几乎不动的合约看起来像全市场波动范围最大的合约。
#
# 成交量为零的 K 线也没有日内区间：最高价和最低价沿用合约上次成交时的数值，因此两者的差距衡量的是报价有多久，而非当天
# 的不确定性。在这样的 K 线上，只有收盘价值得保留。

# %%
suspect = (pl.col("high") > 0.0) & (
    (pl.col("open") == 0.0) | (pl.col("low") == 0.0) | (pl.col("close") == 0.0)
)
artifacts = raw.filter(suspect).select(
    "timestamp", "symbol", "open", "high", "low", "close", "volume"
)
print(f"Bars with a zero price field alongside a positive high: {len(artifacts)}")
artifacts.head(8)

# %%
traded = pl.col("volume") > 0
kalshi = (
    raw.sort("symbol", "timestamp")
    .with_columns(
        # 将不可能的收盘价置空，再向前填充最近一次真实价格。只允许向前填充：
        # 反向填充会把较晚的价格放到较早日期上，这正是本章要避免的前视偏差，
        # 而且填完后无法看出曾经发生过这种错误。
        pl.when((pl.col("close") == 0.0) & (pl.col("high") > 0.0))
        .then(None)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    .with_columns(pl.col("close").forward_fill().over("symbol"))
    .with_columns(
        # 没有成交的 K 线是以收盘价为准的平坦快照，不代表价格区间。
        pl.when(traded).then(pl.col("open")).otherwise(pl.col("close")).alias("open"),
        pl.when(traded).then(pl.col("high")).otherwise(pl.col("close")).alias("high"),
        pl.when(traded).then(pl.col("low")).otherwise(pl.col("close")).alias("low"),
    )
)
print(f"Bars with no usable close after the repair: {kalshi['close'].null_count()}")
print(
    f"Prices still outside the zero-to-one range: {kalshi.filter((pl.col('close') < 0) | (pl.col('close') > 1)).height}"
)

# %% [markdown]
# <a id="3-the-contract-universe"></a>
#
# ## 3. 合约范围
#
# 移除伪影后，可以从三个方面概括每份合约：概率起点和终点、概率发生变化的次数，以及因有人成交而发生变化的次数。

# %%
summary = (
    kalshi.sort("timestamp")
    .group_by("symbol")
    .agg(
        pl.col("close").first().alias("first_probability"),
        pl.col("close").last().alias("last_probability"),
        (pl.col("close").max() - pl.col("close").min()).alias("probability_range"),
        pl.col("close").diff().ne(0).sum().alias("days_the_price_moved"),
        (pl.col("volume") > 0).sum().alias("days_traded"),
        pl.len().alias("bars"),
    )
    .sort("probability_range", descending=True)
)
summary

# %% [markdown]
# 最后两列之间的差距就是这份数据的核心。价格变动远比成交频繁，因为无论是否有人主动成交，报价都可能更新。这并非缺陷——更新
# 后的报价仍然包含信息——但它决定了基于该序列计算的统计量衡量的是报价修订，而非交易。

# %% [markdown]
# <a id="4-a-threshold-ladder-is-a-distribution"></a>
#
# ## 4. 阈值阶梯构成一个分布
#
# 这里的合约均围绕联邦基金利率，其中多份合约对应同一次会议、但设有不同阈值。每份合约都在利率*高于*自身阈值时支付，因此
# 按阈值顺序读取某次会议的合约，就能得到市场隐含的利率生存函数：利率超过每个水平的概率。
#
# 这一结构必须满足排序关系。更高的阈值更难超过，因此市场给出的概率不能高于较低阈值对应的概率。
#
# 检查这些价格的排序是**诊断，而非套利检验**，因为价格是买价。若两份合约的价差不同，较高阈值的买价可能高于较低阈值的
# 买价，但二者中间价仍然排序正确，且没有可交易的套利机会：套利需要比较较高阈值的买价与较低阈值的卖价，并计入费用。
#
# 因此，违反排序只能说明买价顺序被打破，并不能说明原因。价差宽度不同或报价新旧不同都可能导致这种情况；要区分原因需要卖价，
# 而该数据源没有提供卖价。这个检查仍然有价值，因为从不违反排序的数据源，其报价变化是协同的；使用任何一个价格前都应了解
# 这一特性。

# %% [markdown]
# 下载器配置了六个 Kalshi 序列，只有利率序列的代码包含会议和阈值信息，因此阈值阶梯只从代码符合该结构的合约构建，而不是
# 使用所有已加载数据。其他序列的合约会作为未解析行保留在 Notebook 中，不会导致崩溃，更不会从错误的代码片段中误读阈值。

# %%
THRESHOLD_TICKER = r"^KXFED-(?<meeting>[0-9]{2}[A-Z]{3})-T(?<threshold>[0-9]+(?:\.[0-9]+)?)$"

# 先筛出阈值合约，再取它们自身的最新日期：若先取整个面板的最新日期，
# 只要其他序列的成交时间更晚，结果就会为空。
threshold_contracts = (
    kalshi.with_columns(parsed=pl.col("symbol").str.extract_groups(THRESHOLD_TICKER))
    .unnest("parsed")
    .drop_nulls("meeting")
    .with_columns(pl.col("threshold").cast(pl.Float64))
)
ladder = (
    threshold_contracts.filter(pl.col("timestamp") == threshold_contracts["timestamp"].max())
    .select("meeting", "threshold", "symbol", probability="close")
    .sort("meeting", "threshold")
    if not threshold_contracts.is_empty()
    else threshold_contracts.select("meeting", "threshold", "symbol", probability=pl.col("close"))
)
print(f"Contracts loaded: {kalshi['symbol'].n_unique()}")
print(f"Of those, rate-threshold contracts: {threshold_contracts['symbol'].n_unique()}")
violations = ladder.with_columns(rises=pl.col("probability").diff().over("meeting") > 0).filter(
    pl.col("rises")
)
print(f"Meetings with a threshold ladder: {ladder['meeting'].n_unique()}")
print(f"Places where a higher threshold's bid exceeds a lower threshold's: {len(violations)}")
ladder

# %%
# 合约数量相同时按会议标签打破平局，确保每次运行都绘制同一场会议。
widest_meeting = (
    ladder.group_by("meeting").len().sort(["len", "meeting"], descending=[True, False])["meeting"]
)
fig = px.line(
    ladder.filter(pl.col("meeting") == widest_meeting[0]).to_pandas()
    if len(widest_meeting)
    else ladder.to_pandas(),
    x="threshold",
    y="probability",
    markers=True,
    title="A ladder of thresholds prices the whole distribution of outcomes",
    labels={
        "threshold": "Rate threshold (%)",
        "probability": "Probability the rate is above the threshold",
    },
    color_discrete_sequence=[COLORS["blue"]],
)
fig.update_layout(height=380, yaxis_tickformat=".0%", yaxis_range=[0, 1.02])
show_plotly_with_alt(
    fig,
    "Line chart with markers of the probability the federal funds rate exceeds each traded "
    "threshold at one meeting, falling from near certainty at the lowest threshold to almost "
    "nothing at the highest, with the steepest fall between the middle two.",
)

# %% [markdown]
# 曲线在市场认为可能发生的阈值之间下降最快，概率质量也集中在那里。相邻两点之差大致等于利率落在这两个水平之间的概率；这
# 只是近似，因为每个点都是买价，两买价之差包含两边的价差。

# %% [markdown]
# <a id="5-how-the-probabilities-moved"></a>
#
# ## 5. 概率如何变化
#
# 随时间推移，每份合约的价格都会反映市场观点的变化。阈值接近预期利率的合约会发生变动；远高于或低于预期利率的合约则维持
# 在原位，因为没有什么消息会合理地改变其结算结果。

# %%
most_movement = summary.head(3)["symbol"].to_list()
paths = kalshi.filter(pl.col("symbol").is_in(most_movement)).sort("timestamp")

fig = px.line(
    paths.to_pandas(),
    x="timestamp",
    y="close",
    color="symbol",
    title="Thresholds near the expected rate move; the rest stay pinned",
    labels={"timestamp": "Date", "close": "Implied probability", "symbol": ""},
    color_discrete_sequence=[COLORS["blue"], COLORS["amber"], COLORS["copper"]],
)
fig.update_layout(
    height=400,
    yaxis_tickformat=".0%",
    yaxis_range=[0, 1.05],
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)
show_plotly_with_alt(
    fig,
    "Line chart of the implied probability of the three contracts whose prices moved most, each "
    "a step function that holds a level for weeks and then jumps.",
)

# %% [markdown]
# 每条路径都呈阶梯状而非曲线；这是样本的形状，不是市场本身的形状：三个月里每份合约只有少数几次价格修订，因此各次修订之间
# 的序列按构造就是平坦的。

# %%
meetings = sorted(
    kalshi.with_columns(meeting=pl.col("symbol").str.split("-").list.get(1))["meeting"].unique()
)
fig = make_subplots(
    rows=len(meetings),
    cols=1,
    shared_xaxes=True,
    subplot_titles=[f"Meeting {m}" for m in meetings],
    vertical_spacing=0.08,
)
for row, meeting in enumerate(meetings, 1):
    for symbol in sorted(kalshi.filter(pl.col("symbol").str.contains(meeting))["symbol"].unique()):
        series = kalshi.filter(pl.col("symbol") == symbol).sort("timestamp")
        fig.add_trace(
            go.Scatter(
                x=series["timestamp"],
                y=series["close"],
                mode="lines",
                name=symbol.split("-T")[-1] + "%",
                showlegend=(row == 1),
            ),
            row=row,
            col=1,
        )
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05], row=row, col=1)
fig.update_layout(
    height=250 * len(meetings),
    title_text="Each meeting's ladder holds its ordering as the whole curve shifts",
)
show_plotly_with_alt(
    fig,
    "One panel per Federal Open Market Committee meeting, each showing the implied probability "
    "path of every traded threshold for that meeting. Within each panel the lines keep their "
    "vertical ordering throughout.",
)

# %% [markdown]
# <a id="6-features-and-what-this-sample-supports"></a>
#
# ## 6. 特征以及样本能够支持什么
#
# 利率敏感策略从该数据源中提取的特征，与任何概率路径所提示的相同：近期变动幅度、变动的波动程度、相对于近期范围的位置，
# 以及概率是否已接近确定。
#
# 我们有意不使用日内区间。修复后，未成交 K 线的最高价和最低价都等于收盘价，因此除 5 根有成交的 K 线外，区间特征均为零；
# 它衡量的将是修复方式，而非市场。

# %%
features = kalshi.sort("symbol", "timestamp").with_columns(
    probability_change=(pl.col("close") - pl.col("close").shift(MOMENTUM_DAYS)).over("symbol"),
    probability_volatility=pl.col("close").diff().rolling_std(VOLATILITY_DAYS).over("symbol"),
    # 若价格在整个窗口内都未变化，就没有可用于标准化的尺度，因此该处 z-score 未定义。
    # 若用零替代，就会被理解为“恰好等于均值”。
    probability_zscore=(
        pl.when(pl.col("close").rolling_std(VOLATILITY_DAYS) > 0)
        .then(
            (pl.col("close") - pl.col("close").rolling_mean(VOLATILITY_DAYS))
            / pl.col("close").rolling_std(VOLATILITY_DAYS)
        )
        .otherwise(None)
    ).over("symbol"),
    near_certain=(
        (pl.col("close") > 1 - CONFIDENT_PROBABILITY) | (pl.col("close") < CONFIDENT_PROBABILITY)
    ).cast(pl.Int8),
)

defined = features.select(
    pl.len().alias("bars"),
    pl.col("probability_change").is_not_null().sum().alias("change_defined"),
    (pl.col("probability_change") != 0).sum().alias("change_non_zero"),
    pl.col("probability_zscore").is_not_null().sum().alias("zscore_defined"),
)
defined

# %% [markdown]
# 最后两列正是本节要测量的内容。动量特征在大多数 K 线上都有定义，但只有少数非零；只要价格在整个窗口内保持不变，z-score
# 就未定义。用这些列拟合模型，相当于把少数事件伪装成日面板来拟合。
#
# 这说明的是当前快照的情况，而不是方法本身的问题。这里的构造是正确的；等市场历史变长后，数据源就能支持它。读者应从表格中
# 记住的是：使用特征前，先统计它有多少个真实有效的取值。

# %%
features.select(
    "timestamp",
    "symbol",
    "close",
    "probability_change",
    "probability_volatility",
    "probability_zscore",
    "near_certain",
).tail(8)

# %% [markdown]
# <a id="7-saving-the-feature-panel"></a>
#
# ## 7. 保存特征面板

# %%
output_file = OUTPUT_DIR / "kalshi_features.parquet"
features.write_parquet(output_file)
print(f"Wrote {len(features):,} rows to {output_file}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. 二元合约的价格就是概率，两者之间不需要模型；这正是预测市场值得关注的原因：其他预测进入流程前都要校准，而这里直接给出
#    报价。不过要先确认数据源记录的是什么价格。这里记录的是 YES 方当前最高挂单买价，因此相对于市场观点低了一个价差；
#    流动性差的订单簿会让价差变得很大。
# 2. 同一事件的一组阈值合约构成一个分布，值得检查其顺序：较高阈值的概率不能超过较低阈值。在仅有买价的数据中，这项检查
#    是报价陈旧程度的诊断，而非套利检验，因为套利需要比较买价与卖价。
# 3. 区分发生过成交的 K 线与向前承接报价的 K 线。承接的报价仍包含信息，但对二者一起计算的统计量衡量的是报价修订；名称
#    指向成交量或日内区间的特征，实际衡量的则是承接报价。
# 4. 只向前修复，绝不向后填充。用未来值填补开头的缺口，会把明天的价格放到今天的日期上，而下游不会显示这一错误。
# 5. 对特征建模前，先统计有多少取值是真实有效的。如果一列每行都有定义，却只有少数行非零，那它只是形式上的面板。
#
# **下一步**：[`13_polymarket_prediction_markets`](13_polymarket_prediction_markets.ipynb) 将介绍未受监管的交易平台，其交易量高出
# 数个数量级，权衡因素也有所不同。
