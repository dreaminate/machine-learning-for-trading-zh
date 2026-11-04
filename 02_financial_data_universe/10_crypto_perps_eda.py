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
# <a id="crypto-perps-exploratory-data-analysis"></a>
#
# # 加密货币永续合约：探索性数据分析
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 研究目的
#
# 分析 Binance Futures 的 19 个永续合约小时频 OHLCV 数据，以及反映永续合约与现货基差的
# 8 小时 Premium Index。在第 6 章开始策略研究前，先明确数据形状、单位、覆盖范围与
# OHLC 完整性。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 使用标准 loader 读取小时频 OHLCV 和 8 小时 Premium Index。
# - 明确 Premium Index 的单位：以小数存储，显示百分比时乘以 100。
# - 量化 OHLCV 与 Premium 数据跨频率关联后的覆盖率。
# - 检查 OHLC 不变量与时间戳缺口。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# §2.2，“The asset-class market data landscape”中的数字资产部分。
#
# <a id="prerequisites"></a>
#
# ## 前置知识与数据
#
# - 熟悉股票日频 OHLCV 数据，见 `01_us_equities_eda`。
# - `$ML4T_DATA_PATH/crypto/` 中已有 Binance Futures OHLCV 与 Premium Parquet。
# - 方法分析将在 `11_crypto_premium_analysis` 中继续；案例研究流程位于
#   `case_studies/crypto_perps_funding/`。

# %%
"""加密货币永续合约探索性数据分析：小时级 OHLCV 与溢价指数。"""

import plotly.graph_objects as go
import polars as pl

from data import load_crypto_perps, load_crypto_premium
from utils.data_quality import check_ohlc_invariants, per_asset_stats
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 已声明参数
#
# `MAX_SYMBOLS` 为 0 时会加载全部代码。CI 会覆盖该参数以缩小 Notebook 数据规模，因此必须将其传给数据加载器，
# 不能只声明在旁边而不实际使用。

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# 溢价直方图横轴的半宽，单位为百分比。分布的标准差约为 0.1%，因此该区间向两侧各延伸数个标准差，但仍远小于
# 尾部的完整范围。
PREMIUM_AXIS_PCT = 0.5

# %% [markdown]
# <a id="1-load-and-inspect-ohlcv"></a>
#
# ## 1. 读取并检查 OHLCV
#
# Binance Futures 19 种加密资产的小时频 OHLCV。市场全年无休，每年约 8,760 小时，
# 而股票市场通常只有 252 个交易日。

# %%
ohlcv = load_crypto_perps(frequency="1h", max_symbols=MAX_SYMBOLS)

print("=== OHLCV Dataset ===")
print(f"Shape: {ohlcv.shape}")
print(f"Columns: {ohlcv.columns}")

# %%
# 数据结构概览
print("\nSchema:")
for col, dtype in ohlcv.schema.items():
    print(f"  {col}: {dtype}")

# %% [markdown]
# <a id="2-coverage-summary"></a>
#
# ## 2. 数据覆盖概览

# %%
# 合约代码与日期范围
symbols = ohlcv["symbol"].unique().sort().to_list()
print("=== Coverage ===")
print(f"Number of symbols: {len(symbols)}")
print(f"\nSymbols: {', '.join(symbols)}")

# %%
# 整体日期范围
date_range = ohlcv.select(
    [
        pl.col("timestamp").min().alias("start"),
        pl.col("timestamp").max().alias("end"),
        pl.col("timestamp").n_unique().alias("unique_hours"),
    ]
)

print(f"\nDate range: {date_range['start'][0]} to {date_range['end'][0]}")
print(f"Unique hours: {date_range['unique_hours'][0]:,}")

# %%
# 按合约汇总统计量
symbol_stats = per_asset_stats(
    ohlcv,
    time_col="timestamp",
    asset_col="symbol",
    price_col="close",
    volume_col="volume",
)

print("\nSymbol Statistics (top 5 by volume):")
symbol_stats.sort("avg_volume", descending=True).head(5)

# %% [markdown]
# <a id="contracts-list-at-different-dates"></a>
#
# ### 不同日期的合约数量
#
# 资产池并非固定：从 2020 年起就有 BTC 和少数主要币种，较新的合约（例如 2023 年上线的 SUI）则在之后才开始
# 出现。按月统计不同代码数量，可以明确显示合约分批加入的过程；任何横截面信号都必须考虑这一覆盖情况。

# %%
active_by_month = (
    ohlcv.with_columns(pl.col("timestamp").dt.truncate("1mo").alias("month"))
    .group_by("month")
    .agg(pl.col("symbol").n_unique().alias("contracts"))
    .sort("month")
)

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=active_by_month["month"].to_list(),
        y=active_by_month["contracts"].to_list(),
        mode="lines",
        line=dict(color=COLORS["blue"], width=2, shape="hv"),
        name="Contracts with data",
    )
)
fig.update_layout(
    title="Perpetual contracts with data, by month",
    xaxis_title="Month",
    yaxis_title="Contracts",
    yaxis_range=[0, 20],
    height=420,
)
show_plotly_with_alt(
    fig,
    "A step line counting how many perpetual contracts have data in each month, from 2020 to the end of the sample. It rises in discrete jumps as new contracts list and does not fall.",
)

# %% [markdown]
# <a id="3-premium-index-data"></a>
#
# ## 3. Premium Index 数据
#
# Premium Index 用于衡量永续合约价格相对标的指数的偏离程度。人们常把它描述为两种价格之间的简单相对差；这种
# 说法有助于建立直觉，但在后续分析中存在关键误差：Binance 根据相对于价格指数的*影响买价和卖价*计算该值；
# 当指数落在这两个报价之间时，其中一项会归零。下方数据质量部分会给出精确定义及其后果。
#
# - 正溢价：永续合约可执行买价高于指数。
# - 负溢价：永续合约可执行卖价低于指数。
#
# 仅凭正负号无法判断哪一方支付资金费率。资金费率是溢价经过正利率下限约束后的结果；该下限会将一整段溢价范围——
# 包括零和轻微负值——钉在利率本身，而利率由多头支付。`11_crypto_premium_analysis` 会推导该公式，并测量各种
# 情况出现的频率。
#
# <a id="units"></a>
#
# ### 单位
#
# Premium 值以**小数**而非百分比存储：数值 0.001 表示 0.1%。显示前需乘以 100。列名没有记录采用哪种口径，
# 因此下方打印的取值范围可以帮助判断——只有按其中一种口径解读，数值才合理。

# %%
premium = load_crypto_premium(frequency="8h", max_symbols=MAX_SYMBOLS)
print("=== Premium Dataset ===")
print(f"Shape: {premium.shape}")
print(f"Columns: {premium.columns}")

# %%

premium_range = premium.select(
    [
        pl.col("premium_index_close").min().alias("min"),
        pl.col("premium_index_close").max().alias("max"),
        pl.col("premium_index_close").mean().alias("mean"),
        pl.col("premium_index_close").std().alias("std"),
    ]
)

print("\nPremium Range (decimals):")
print(f"  Mean: {premium_range['mean'][0]:.6f} ({premium_range['mean'][0] * 100:.4f}%)")
print(f"  Std:  {premium_range['std'][0]:.6f} ({premium_range['std'][0] * 100:.4f}%)")
print(f"  Min:  {premium_range['min'][0]:.6f} ({premium_range['min'][0] * 100:.4f}%)")
print(f"  Max:  {premium_range['max'][0]:.6f} ({premium_range['max'][0] * 100:.4f}%)")

# %% [markdown]
# <a id="the-basis-is-small-until-it-is-not"></a>
#
# ### 基差通常很小，但并非总是如此
#
# Premium 几乎总是在不到百分之一的范围内波动，上方打印的范围则展示了极端值会达到多远。分布并不围绕中心质量
# 对称；案例研究中的资金费率策略正是基于这种不对称性，因此值得绘图展示，而非只列成表格。
#
# 为了让中心主体清晰可读，图表对坐标轴进行了截断。若不截断，一个极端偏离值就会决定坐标范围，策略实际交易的
# 观测值会被压缩在一根柱子中。截断半宽在参数中声明，而非直接写进图表；注释还会显示被截断区间之外的数值，因此
# 这一选择并未隐瞒信息。

# %%
premium_pct = (premium["premium_index_close"] * 100).to_list()

fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=premium_pct,
        xbins=dict(start=-PREMIUM_AXIS_PCT, end=PREMIUM_AXIS_PCT, size=PREMIUM_AXIS_PCT / 40),
        marker_color=COLORS["slate"],
        name="Premium (%)",
    )
)
fig.add_vline(x=0, line_color=COLORS["amber"], line_width=1)
fig.add_annotation(
    x=-PREMIUM_AXIS_PCT,
    y=1,
    xref="x",
    yref="paper",
    text=f"tail reaches {min(premium_pct):.1f}%",
    showarrow=False,
    xanchor="left",
    yanchor="top",
    font=dict(color=COLORS["copper"]),
)
fig.update_layout(
    title="Premium index distribution, 8-hourly, axis clipped",
    xaxis_title="Premium (%)",
    yaxis_title="8-hour observations",
    xaxis_range=[-PREMIUM_AXIS_PCT, PREMIUM_AXIS_PCT],
    height=420,
)
show_plotly_with_alt(
    fig,
    f"A histogram of the eight-hourly premium index in percent, with a vertical line at zero "
    f"and the horizontal axis clipped to plus or minus {PREMIUM_AXIS_PCT} percent. The mass is "
    f"a single narrow spike centred on zero, taller than its neighbours, tapering within about "
    f"a fifth of a percent in both directions. An annotation at the top left names how far the "
    f"negative tail runs beyond the clipped range.",
)

# %% [markdown]
# <a id="4-data-quality"></a>
#
# ## 4. 数据质量
#
# 这里的数据是交易所原始 bar，而非调整后面板，因此 OHLC 关系是精确的，而不是近似的：high 是已成交价格中的
# 最大值，low 则是同一组价格中的最小值。数据没有乘以任何调整比例，因此不会出现两个实际相同的价格经不同算术
# 运算后，在 high 和 close 之间留下微小差异的情况。
#
# `check_ohlc_invariants` 使用相对容差进行比较；调整后面板需要这一容差，`03_etfs_eda` 也说明了原因。但对当前
# 文件而言，容差没有需要容忍的误差，因此该单元会将通过率换算回越界 bar 数量：无论偏差多大，只要出现越界，就
# 代表数据采集存在缺陷，而非舍入伪影。与四舍五入为 100% 的百分比相比，越界计数为零能更清楚地表达这一点。

# %%
# 检查 OHLC 不变量
invariants = check_ohlc_invariants(ohlcv)
print(f"OHLC invariants over {len(ohlcv):,} raw hourly bars:")
for row in invariants.iter_rows(named=True):
    breaches = round((100 - row["valid_pct"]) / 100 * len(ohlcv))
    status = "[OK]" if breaches == 0 else "[FAIL]"
    print(f"  {status} {row['check']}: {row['valid_pct']:.4f}%  ({breaches} bars outside)")

# %%
ohlcv_nulls = ohlcv.null_count().sum_horizontal()[0]
premium_nulls = premium.null_count().sum_horizontal()[0]
print(f"Null values: OHLCV={ohlcv_nulls}, Premium={premium_nulls}")

# %% [markdown]
# <a id="a-point-mass-and-how-to-tell-what-makes-one"></a>
#
# ### 点质量，以及如何判断其成因
#
# 两个文件中都没有 null。这一结果的意义取决于缺失值的编码方式：记录为 null 的缺失会被空值检查发现，而记录为
# 看似有效数值的缺失则不会。因此，值得检查第二种情况。
#
# Premium Index 中存在一个明显的候选情况。它是一个连续量，精确存储到小数点后八位，标准差约为 0.001；但其中
# 很大比例的收盘值恰好等于零——以这种精度表示连续分布时，基本不应出现这样的数值。

# %%
_close = pl.col("premium_index_close")
_zero_rows = premium.filter(_close == 0)
_nonzero = premium.filter(_close != 0)["premium_index_close"].abs()

print(
    f"Premium closes of exactly zero: {_zero_rows.height:,} of {len(premium):,} "
    f"({100 * _zero_rows.height / len(premium):.2f}%)"
)
print(f"Smallest non-zero magnitude in the file: {_nonzero.min():.10f}")
print(f"Standard deviation of the close:         {premium['premium_index_close'].std():.6f}")
print(
    f"  so the storage quantum is 1/{premium['premium_index_close'].std() / _nonzero.min():,.0f} "
    f"of a standard deviation"
)

# %% [markdown]
# 七分之一的观测值落在分布中其他部分从未取到的数值上。一个诱人的解释是：这些其实是缺失值，只是被写成零——
# 这种占位符符合数据结构，因此空值计数不会发现它们。
#
# **这种解释是错误的，本节要说明的正是它错在哪里。** 将点质量视为数据缺陷之前，应先阅读该指标的定义。Binance
# 按如下公式计算 Premium Index：
#
# $$\frac{\max(0,\ \text{Impact Bid} - \text{Price Index}) - \max(0,\ \text{Price Index} - \text{Impact Ask})}{\text{Price Index}}$$
#
# 当价格指数位于 Impact Bid 和 Impact Ask 之间时，分子中的两项都为零。该公式包含一个宽度恰好等于影响价差的
# **死区**；在死区内，输出不是近似为零，而是精确为零。指标定义本身就会产生这个点质量，其含义是“无需支付溢价”，
# 这是一次测量结果，而不是缺失值。
#
# <a id="distinguishing-a-dead-zone-from-missing-data"></a>
#
# ### 区分死区与缺失数据
#
# 两者都会形成点质量，因此仅凭计数无法区分。可以根据该比例与什么因素相关来判断。未发布属于运维故障，没有理由
# 随市场结构呈现规律排序；而宽度等于影响价差的死区则有明确机制：流动性稀薄时价差较宽，指标也就更容易落入死区内。

# %%
zero_rate_by_symbol = (
    premium.group_by("symbol")
    .agg((_close == 0).mean().alias("zero_rate"))
    .join(
        ohlcv.with_columns((pl.col("close") * pl.col("volume")).alias("dollar_volume"))
        .group_by("symbol")
        .agg(pl.col("dollar_volume").median().alias("median_hourly_dollar_volume")),
        on="symbol",
        how="inner",
    )
    .sort("zero_rate")
)
print("Share of premium closes at exactly zero, against a liquidity proxy:")
zero_rate_by_symbol

# %% [markdown]
# 从流动性最好的合约到最稀薄的合约，零值比例大致单调变化，且相差超过 50 倍。这正是死区机制的预测：死区宽度
# 由影响价差决定；流动性稀薄时价差较宽，因此稀薄合约更容易落入死区。发布故障没有类似机制——发布故障不会按
# 流动性排序——但这种关联只是支持死区解释的证据，并不能排除故障。该关联本身无法排除任何情况；真正能回答问题
# 的是，指标定义会构造性地产生精确零值，因此无需借助数据缺陷来解释点质量。
#
# 还有一项值得统计，同时也有一种解读应当避免：受影响的行中，不到 1% 的记录四个 Premium 字段全为零，因此这些
# 并非空白记录。下方年度表格显示零值比例有所下降，但不应过度解读：年度频率无法区分价差收窄、故障得到修复，
# 还是合约上市使资产池构成变化。展示这一结果是因为其变化形态值得观察，而不是因为它能识别原因。

# %%
_all_four_zero = premium.filter(
    (pl.col("premium_index_open") == 0)
    & (pl.col("premium_index_high") == 0)
    & (pl.col("premium_index_low") == 0)
    & (_close == 0)
).height

zero_by_year = (
    premium.with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(pl.len().alias("observations"), (_close == 0).mean().alias("share_exactly_zero"))
    .sort("year")
)
print(f"Rows where all four premium fields are zero: {_all_four_zero:,} of {_zero_rows.height:,}")
print(f"Symbols affected: {_zero_rows['symbol'].n_unique()} of {premium['symbol'].n_unique()}")
zero_by_year

# %% [markdown]
# <a id="what-to-carry-forward"></a>
#
# ### 后续分析应保留的结论
#
# 不要根据数值是否为零进行筛选。指标定义会在正常市场条件下产生精确零值，因此零值并不能说明数据有问题；如果将
# 这些值全部丢弃，就会损失七分之一的观测值，以及最稀薄合约三分之一的历史记录。
#
# 这是关于规则的结论，而非针对任何单独行的结论。某个零值究竟来自死区，还是来自发布失败后被写成零，无法从该文件
# 判断：两种情况都会产生相同数值，文件中没有信息能够区分。要确定原因，需要交易所自身的发布记录。指标定义能确定
# 的是，点质量无需依赖数据缺陷即可解释，因此没有理由过滤零值。
#
# 可以确定的是，`premium_index_close` 在精确零值处有大量并列观测；对流动性最差的合约而言，零值可占观测总量的
# 三分之一。任何基于该列排序或标准化的特征——例如滚动分位数或 z-score——在这些标的上的分布都有三分之一的质量
# 集中在同一个点上。基于排名的变换如何处理并列值，值得主动选择，而不应无意中继承默认行为。
#
# 还有一个适用于其他数据集的普遍教训：**派生指标中的点质量，首先是公式的性质，然后才可能是数据缺陷。** 阅读
# 指标定义只需几分钟。上方计算的所有计数都与两种解释相容——零值频率、非零极值、年度下降趋势和空值计数，在两种
# 情况下看起来都一样——因此，无论如何统计，都无法仅凭该文件决定应采信哪种解释。指标定义给出了答案：完全无需
# 假定存在数据缺陷。

# <a id="gaps-in-the-hourly-grid"></a>
#
# ### 小时网格中的缺口
#
# 检查覆盖所有代码，而非只选一个参考品种。若只检查 BTC，就只抽查最不可能有缺口的合约——它流动性最好、上市时间
# 最长——并将其数据完整性当作整个数据集的情况。流动性稀薄或近期才上市的合约才更可能出现缺口，这正是执行检查的
# 原因。

# %%
gaps = (
    ohlcv.sort(["symbol", "timestamp"])
    .with_columns(
        pl.col("timestamp").diff().dt.total_hours().over("symbol").alias("hours_since_previous")
    )
    .filter(pl.col("hours_since_previous") > 1)
)

gaps_by_symbol = (
    gaps.group_by("symbol")
    .agg(
        pl.len().alias("gaps"),
        pl.col("hours_since_previous").max().alias("longest_gap_hours"),
        (pl.col("hours_since_previous") - 1).sum().alias("missing_hours"),
    )
    .sort("missing_hours", descending=True)
)

print(f"Symbols with at least one gap: {gaps_by_symbol.height} of {ohlcv['symbol'].n_unique()}")
if gaps_by_symbol.height:
    print(f"Longest single gap: {gaps['hours_since_previous'].max():.0f} hours")
gaps_by_symbol.head(10)

# %% [markdown]
# <a id="5-joining-ohlcv-and-premium"></a>
#
# ## 5. 关联 OHLCV 与 Premium
#
# 两个数据框的发布频率不同：OHLCV 每小时发布一次，Premium Index 每八小时发布一次。因此按完全相同的时间戳
# 连接，只会为八根小时 bar 中的一根匹配到溢价值，其余都会是 null。
#
# 这个结果值得计算一次，因为它看起来像覆盖率指标，实际却不是。它测量的是两种发布频率之比。Premium 文件中并无
# 数据缺失，因此无论数据质量提升多少，这个比例都不会提高。

# %%
exact = ohlcv.join(premium, on=["timestamp", "symbol"], how="left")
_matched = exact.filter(pl.col("premium_index_close").is_not_null()).height

print(f"OHLCV rows:   {len(ohlcv):,}")
print(f"Premium rows: {len(premium):,}")
print(f"Exact-timestamp match: {_matched:,} of {len(exact):,} ({100 * _matched / len(exact):.1f}%)")
print(f"Ratio of the two publication frequencies: 1 in {len(ohlcv) / len(premium):.1f}")

# %% [markdown]
# 匹配率与频率之比是同一个数值，这正是识别依据。如果将匹配率报告为数据质量问题，描述的其实是日历，而非数据。
#
# **下游分析需要的是每个小时有效的溢价值**，也就是在该小时已经实际可用的最新值。这与按同一时间戳进行精确匹配
# 不同；若未意识到这一差异，就可能引入前视错误。
#
# Binance 用 bar 的**开盘时间**作为时间戳。时间戳为午夜的溢价 bar 覆盖午夜到 8 点，因此其收盘值要到 8 点才可知；
# 若将其连接到午夜之后的小时数据，就会给 Notebook 提供未来八小时的信息。案例研究也说明了相同约定，并采用相同
# 方式进行修正（`case_studies/crypto_perps_funding/02_labels.py`，B 节）。
#
# 因此，首先将 Premium 时间戳向前移动一个 bar 周期。移动后，行时间戳表示其收盘值可用的时刻；基于该时间执行
# as-of join 才满足时点正确性，而不只是看起来合理。
#
# 两个数据框都按 symbol 和 timestamp 排序，这是分组 as-of join 的要求。`check_sortedness=False` 表示由调用方
# 保证排序，而不是要求 Polars 验证；涉及 `by` 分组后，Polars 无法完成这种验证。若保留默认值，每次运行都会发出
# 相关警告，并将警告写入渲染后的 Notebook。

# %%
PREMIUM_BAR_HOURS = 8

premium_available = premium.with_columns(
    (pl.col("timestamp") + pl.duration(hours=PREMIUM_BAR_HOURS)).alias("timestamp"),
    pl.col("timestamp").alias("premium_bar_opened"),
    (pl.col("timestamp") + pl.duration(hours=PREMIUM_BAR_HOURS)).alias("premium_published"),
).sort(["symbol", "timestamp"])

combined = ohlcv.sort(["symbol", "timestamp"]).join_asof(
    premium_available,
    on="timestamp",
    by="symbol",
    strategy="backward",
    check_sortedness=False,
    suffix="_premium",
)

missing_premium = combined.filter(pl.col("premium_index_close").is_null()).height
print(
    f"As-of join leaves {missing_premium:,} of {len(combined):,} hourly bars without a premium "
    f"({100 * missing_premium / len(combined):.2f}%)"
)

# %% [markdown]
# 仅凭该计数无法有效检查覆盖范围，因此有必要解释原因，而非直接把它当作结果引用。没有容差限制的向后 as-of join
# 会为每个标的首次发布之后的所有小时匹配到*某个*值。如果交易所漏发一次结算值，连接并不会报告缺口，而会静默地
# 将先前的值延续过去。因此，未匹配行数为零，既可能表示数据完整，也可能与文件中存在大量空洞相容。
#
# 区分这两种情况要看数据陈旧程度，并从数值实际可用时刻计算，而不是从 bar 开盘时刻计算——两者相差完整一个结算
# 周期；如果使用错误的时刻，所有数据年龄都会偏差这么多。按八小时网格发布的值会在八小时后被替换，因此读取时其
# 数据年龄应始终小于一个周期。若年龄恰好等于一个周期，就表示新发布值尚未到达，因此检查使用的是大于等于条件。

# %%
staleness = combined.drop_nulls("premium_index_close").with_columns(
    (pl.col("timestamp") - pl.col("premium_published")).dt.total_hours().alias("premium_age_hours")
)
_stale = staleness.filter(pl.col("premium_age_hours") >= PREMIUM_BAR_HOURS)

print(
    f"Premium age when read, from publication: median "
    f"{staleness['premium_age_hours'].median():.0f}h, max "
    f"{staleness['premium_age_hours'].max():.0f}h"
)
print(
    f"Hourly bars reading a premium that should already have been replaced: "
    f"{_stale.height:,} ({100 * _stale.height / staleness.height:.2f}%)"
)
if _stale.height:
    print(
        _stale.group_by("symbol")
        .agg(pl.len().alias("bars"), pl.col("premium_age_hours").max().alias("worst_age_hours"))
        .sort("bars", descending=True)
        .head(10)
    )

# %% [markdown]
# 陈旧度检查发现了匹配计数无法发现的问题。几乎每根小时 bar 都匹配到了某个值，但其中半个百分点匹配到的值本应
# 已被交易所替换。最严重的情况并非稍微延迟：一个标的读取到了两个月以上的旧溢价值；另有一次较短中断在同一日期
# 影响了资产池中的大多数标的，持续数天。
#
# 两者都是 Premium 文件内部的缺口：指数漏掉了部分结算值，但合约仍继续交易。案例研究的 `02_labels.py` 从另一
# 侧描述了同一问题：合约交易期间有些结算时点缺少指数数据，因此二者并非由相同的行组成。
#
# 这一教训并不限于当前文件。as-of join 不会失败，因此不会报告缺口；它只会返回最近一次找到的值。若根据连接后的
# null 数量宣称覆盖完整，所说明的只是序列是否曾开始发布，而非是否持续发布。要检测缺口，应将匹配值的年龄与数据源
# 的发布计划进行比较。

# %% [markdown]
# 剩余未匹配行与精确时间戳连接报告的缺失类型不同，下一个单元会检查具体类型。如果这些行位于某标的首次发布 Premium
# 之前，那么这是历史起始边界，随时间自然消失；如果它们散布在某标的历史中间，则说明 Premium 文件存在缺口。比较时
# 必须使用连接所采用的发布时间轴：若改为按 bar 开盘时刻衡量，每个标的历史起始处的第一个周期都会被错误报告为内部
# 缺口。

# %%
_first_premium = premium_available.group_by("symbol").agg(
    pl.col("timestamp").min().alias("premium_starts")
)
_unmatched = (
    combined.filter(pl.col("premium_index_close").is_null())
    .join(_first_premium, on="symbol", how="left")
    .with_columns((pl.col("timestamp") < pl.col("premium_starts")).alias("before_first_premium"))
)

if _unmatched.height:
    _before = _unmatched.filter(pl.col("before_first_premium")).height
    print(f"Unmatched bars before the symbol's first premium: {_before:,} of {_unmatched.height:,}")
    print("Remaining unmatched bars by symbol:")
    print(
        _unmatched.filter(~pl.col("before_first_premium"))
        .group_by("symbol")
        .agg(pl.len().alias("bars"), pl.col("timestamp").min().alias("earliest"))
        .sort("bars", descending=True)
        .head(10)
    )
else:
    print("Every hourly bar carries a premium.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **加密货币市场连续交易**，因此每个标的每年约有 8,760 行小时数据，而股票约有 252 行日频数据。上方所有
#    数量统计都基于这一差异，因此此处不再引用具体数字，因为快照扩展后数量会变化。
#
# 2. **资产池并非固定。** 合约在不同日期上市，数量只增不减，因此横截面信号是在成员不断变化的资产池上计算的。
#    月度图表明确展示了分批上市过程，而不是把这一问题留给下游分析发现。
#
# 3. **Premium Index 以小数而非百分比存储。** 如果误解这一点，所有基差数值都会放大或缩小 100 倍；列名并未标明
#    文件采用的口径。应根据打印出的取值范围判断。
#
# 4. **跨频率精确连接反映的是日历频率，而非数据覆盖情况。** OHLCV 为小时频，Premium Index 为八小时频，因此按
#    精确时间戳连接只会匹配八分之一的 bar；这一比例来自两种数据的发布频率，而非覆盖问题。
#
# 5. **as-of join 要经过两项修正才有意义。** Binance 用 bar 的*开盘时刻*作为时间戳，因此若按原始时间戳连接，
#    每个小时都会匹配到一条还需八小时才会可知的溢价；应先将溢价时间轴向后移动一个 bar 周期。其次，as-of join
#    不会失败——它只返回最近一次找到的值——因此 null 数量只能说明序列是否曾经开始发布。只有根据发布网格计算每条
#    匹配记录的年龄，才能发现内部缺口；该检查发现一个标的读取了两个月以上的陈旧溢价值。
#
# 6. **缺口检查覆盖所有代码**，因为流动性稀薄和近期上市的合约才是执行检查的原因。BTC 是 19 个合约中流动性最好、
#    上市时间最长的一个；若只检查 BTC，就等于抽查最不容易发现问题的合约，并将其结果当作整个数据集的状况。
#
# 7. **点质量首先是公式的性质，其次才可能是数据缺陷。** 七分之一的 Premium 收盘值精确为零，看起来像占位符，
#    实际并非如此。Binance 的定义中存在一个宽度等于影响价差的死区；在该区间内，指数按定义精确为零。能够验证
#    这一解释的测量也符合公式预测：全资产池的零值比例随流动性变化，最活跃合约远低于 1%，最稀薄合约则达到三分之一。
#    频率、非零极值和年度下降趋势都同样符合占位符解释，因此单独依靠这些统计无法得出结论。应先阅读指标定义。
#
# 8. **这些是交易所原始 bar，因此 OHLC 关系是精确的。** 检查报告越界 bar 数量，而不是根据容差计算百分比，
#    因为未复权数据不存在需要容差吸收的舍入误差。
#
# <a id="next-steps"></a>
#
# ## 后续步骤
#
# - `11_crypto_premium_analysis`：Premium 动态、基差季节性，以及与 8 小时资金费率周期对齐。
# - 第 8 章：为溢价信号进行特征工程（`case_studies/crypto_perps_funding/03_financial_features.py`）。
# - 第 16 章：资金费率套利案例研究的回测。
