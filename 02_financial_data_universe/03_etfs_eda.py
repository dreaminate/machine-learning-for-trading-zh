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
# <a id="etfs--exploratory-data-analysis"></a>
#
# # ETF 探索性数据分析
#
# **Docker 镜像**：`ml4t`
#
# **研究目的**：概览来自 Yahoo Finance 的 100 只 ETF 资产池，并确认 ETF 轮动案例研究所依赖的分组覆盖范围、
# 历史记录和数据质量特征。
#
# **学习目标**：
#
# - 通过 `data.load_etfs` 加载 ETF 面板，并检查其规范数据结构。
# - 量化各代码的覆盖范围，了解这一资产池为何会*增长后趋于平稳*，而非不断增减（对比 `01_us_equities_eda`）。
# - 使用资产池字典中的九组分类，并逐一检查面板与字典中的代码是否一致。
# - 检查 OHLC 不变量和空值率，并比较九个分组之间的流动性。
#
# **书中对应内容**：§2.2，“The asset-class market data landscape”中的 ETP 部分。
#
# **前置条件**：将 `data` 包加入 `PYTHONPATH`；ETF Parquet 文件应位于 `ML4T_DATA_PATH/etfs/market/`。
# 若缺少该文件，运行 `python data/etfs/market/download.py` 下载。

# %%
"""ETF：多资产 ETF 池的探索性数据分析。"""

import numpy as np
import plotly.graph_objects as go
import polars as pl
from ml4t.data.etfs import ETFDataManager

from data import load_etfs
from utils.data_quality import check_ohlc_invariants
from utils.paths import REPO_ROOT
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值
MAX_SYMBOLS = 0  # 0 表示全部 ETF

# %% [markdown]
# <a id="1-load-and-inspect"></a>
#
# ## 1. 加载并检查
#
# ETF 资产池保存在一个 Parquet 文件中，包含多个主要资产类别的日频 OHLCV 数据。下方加载过程会报告代码数量
# 和数据行数。

# %%
etfs = load_etfs()

print("=== ETF dataset ===")
print(f"Shape: {etfs.shape}")
print(f"Columns: {etfs.columns}")

# %%
# 数据结构概览
print("\nSchema:")
for col, dtype in etfs.schema.items():
    print(f"  {col}: {dtype}")

# %% [markdown]
# <a id="adjusted-prices"></a>
#
# ### 调整后价格
#
# Yahoo Finance 返回的 OHLC 已经过拆股和分红调整。`close` 列就是调整后收盘价，因此无需单独的 `adj_close`
# 列即可计算收益。这与 `01_us_equities_eda` 中的美国股票面板采用相反口径；该面板同时提供原始列和调整后列，
# 在两者之间切换时应注意区分。

# %% [markdown]
# <a id="2-coverage"></a>
#
# ## 2. 覆盖范围
#
# ETF 有多少只、覆盖了多长时间，以及每只 ETF 覆盖了其中多大范围？

# %%
symbols = etfs["symbol"].unique().sort().to_list()
date_range = etfs.select(
    pl.col("timestamp").min().alias("start"),
    pl.col("timestamp").max().alias("end"),
    pl.col("timestamp").n_unique().alias("unique_dates"),
)
full_start = date_range["start"][0]
full_end = date_range["end"][0]

print("=== Coverage ===")
print(f"Number of ETFs: {len(symbols)}")
print(f"Date range:     {full_start} to {full_end}")
print(f"Trading days:   {date_range['unique_dates'][0]:,}")

# %%
# 各代码的首次/末次观测日期和行数
symbol_stats = etfs.group_by("symbol").agg(
    pl.col("timestamp").min().alias("start"),
    pl.col("timestamp").max().alias("end"),
    pl.len().alias("rows"),
)
partial = symbol_stats.filter((pl.col("start") != full_start) | (pl.col("end") != full_end))

print(f"Symbols with full coverage:    {symbol_stats.height - partial.height}")
print(f"Symbols with partial coverage: {partial.height}")

# %% [markdown]
# 大多数 ETF 的成立时间早于面板 2006 年的起始日期；有相当一部分 ETF 在之后才推出，因此其数据起始日期晚于
# `2006-01-03`。没有代码提前*结束*——最后一个日期上每只 ETF 都仍有报价。

# %%
partial.select(["symbol", "start", "end", "rows"]).sort("start")

# %% [markdown]
# <a id="the-universe-grows-and-then-plateaus"></a>
#
# ### 资产池增长后趋于平稳
#
# 统计每年年底有数据的 ETF 数量，呈现出与 `01_us_equities_eda` 股票面板不同的情况。股票面板中的数量先增长
# 数十年，随后下降，这是数据采集过程在中途开始记录退出事件的特征。这里的数量先增加后保持平稳，因为资产池只
# 选定过一次，且每个成员仍有报价；数量上升是因为新产品陆续上市，而不是资产池本身发生了变化。

# %%
years = list(range(full_start.year, full_end.year + 1))
available = [
    symbol_stats.filter((pl.col("start").dt.year() <= y) & (pl.col("end").dt.year() >= y)).height
    for y in years
]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=years,
        y=available,
        mode="lines+markers",
        name="ETFs available",
        line=dict(color=COLORS["blue"], width=2),
    )
)
fig.update_layout(
    title="ETFs with data available at each year-end",
    xaxis_title="Year",
    yaxis_title="ETFs available",
    yaxis_range=[0, 105],
    height=420,
)
show_plotly_with_alt(
    fig,
    "A line counting how many ETFs have data available at each year-end. It climbs steadily "
    "through the first decade as new products launch, reaches the full universe, and then "
    "runs flat to the end of the panel with no decline.",
)

# %% [markdown]
# 随着新产品上市，数量不断增加，随后保持平稳：没有成员退出。这与 `01_us_equities_eda` 中股票面板在末尾数量
# 下降的情况相反；这种差异并非两个市场本身的不同所致。ETF 也会关闭。真正不同的是两个面板的构建方式，而一个
# 从未失去任何成员的资产池正是经过幸存者筛选的特征。

# %% [markdown]
# <a id="3-the-nine-groups"></a>
#
# ## 3. 九个分组
#
# 驱动数据下载的资产池配置文件是 `data/etfs/market/config.yaml`，通过 `ETFDataManager` 读取；该配置将每个
# 代码划分到**九个分组**之一。分类直接取自生成面板的同一份配置，而不是另一个元数据文件，因此两者在构建时就
# 保持同步；我们仍会交叉检查配置中的资产池与价格面板是否逐一匹配。

# %%
config_path = REPO_ROOT / "data" / "etfs" / "market" / "config.yaml"
etf_mgr = ETFDataManager.from_config(str(config_path))

groups = pl.DataFrame(
    [
        {"symbol": symbol, "group": group, "description": info.get("description", "")}
        for group, info in etf_mgr.config.tickers.items()
        for symbol in info["symbols"]
    ]
)

panel_symbols = set(symbols)
config_symbols = set(groups["symbol"].to_list())
print("=== Panel vs config universe ===")
print(f"In panel but not config: {sorted(panel_symbols - config_symbols) or 'none'}")
print(f"In config but not panel: {sorted(config_symbols - panel_symbols) or 'none'}")

group_sizes = groups.group_by("group").agg(pl.len().alias("etfs")).sort("etfs", descending=True)
print(f"\nGroups: {group_sizes.height} | ETFs classified: {group_sizes['etfs'].sum()}")
group_sizes

# %%
fig = go.Figure(
    go.Bar(
        x=group_sizes["etfs"].to_list(),
        y=group_sizes["group"].to_list(),
        orientation="h",
        marker_color=COLORS["slate"],
        text=group_sizes["etfs"].to_list(),
        textposition="outside",
    )
)
fig.update_layout(
    title="ETFs per group",
    xaxis_title="ETFs",
    yaxis=dict(autorange="reversed"),
    height=420,
)
show_plotly_with_alt(
    fig,
    "A horizontal bar chart of how many ETFs each group holds, sorted from largest to "
    "smallest, with the count written at the end of each bar. The largest group holds "
    "several times what the smallest does.",
)

# %% [markdown]
# 各分组规模并不均衡——最大组的 ETF 数量是最小组的数倍——但分组数量之和等于资产池总数，因此没有代码被遗漏或
# 重复计数。这会影响后续按组聚合的分析：各组等权平均并不等于各 ETF 等权平均。

# %% [markdown]
# <a id="4-data-quality"></a>
#
# ## 4. 数据质量

# %%
null_counts = etfs.null_count()
total_nulls = null_counts.sum_horizontal()[0]
zero_volume = etfs.filter(pl.col("volume") == 0)

print("=== Data quality ===")
print(f"Total null values: {total_nulls}")
print(f"Zero-volume rows:  {zero_volume.height} ({100 * zero_volume.height / etfs.height:.3f}%)")

# %% [markdown]
# 接下来使用两种方法检查同一个不变量，而且它们预期会得出不同结果。
#
# `check_ohlc_invariants` 使用按价格缩放的容差进行比较。下方筛选则使用严格比较，正如该检查过去所采用的方式。
# 将两者并排运行后，第三个数值——越界幅度——会说明哪种方法反映的是面板本身，哪种反映的只是自身的算术精度。

# %%
# high 应为 {open, high, low, close} 中的最大值，low 应为最小值
invariants = check_ohlc_invariants(etfs)
print("OHLC invariants:")
for row in invariants.iter_rows(named=True):
    status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
    print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%")

violations = etfs.filter(
    (pl.col("high") < pl.col("low"))
    | (pl.col("high") < pl.col("open"))
    | (pl.col("high") < pl.col("close"))
    | (pl.col("low") > pl.col("open"))
    | (pl.col("low") > pl.col("close"))
)
print(
    f"\nTotal OHLC violations: {violations.height} ({100 * violations.height / etfs.height:.3f}%)"
)

# 越界幅度占该行价格的比例。计数只能说明某些检查失败；幅度大小才能说明失败的性质。
breach = violations.select(
    (
        pl.max_horizontal(
            pl.col("close") - pl.col("high"),
            pl.col("open") - pl.col("high"),
            pl.col("low") - pl.col("close"),
            pl.col("low") - pl.col("open"),
            pl.col("low") - pl.col("high"),
        )
        / pl.col("close")
    ).alias("relative")
)["relative"]
if breach.len():
    print(f"Largest breach: {breach.max():.2e} of the close (median {breach.median():.2e})")
    print(f"Float64 epsilon: {float(np.finfo(np.float64).eps):.2e}")

# %% [markdown]
# 三个数值回答的是不同问题。逐项不变量表指出*哪种*排序关系失败，并显示所有检查都通过。严格比较得到的合并计数
# 表示*有多少*行至少违反一项规则，结果是数百行。越界幅度表示偏离了*多少*，可以据此判断应该相信哪种结果。
#
# 整个面板中最大的越界幅度约等于旁边打印的 float64 精度：这是双精度数能够表示的最小相对差异。在这些行中，
# close 和 high 是同一个价格，但复权计算使两者相差一个比特。调整后面板的四个价格字段分别乘以同一个累积比例，
# 这四次运算的舍入结果并不完全相同。数据本身没有问题，按容差检查的结果才反映了真实情况。
#
# 严格比较对测量结果本身并没有算错；错的是对其含义的解读。对两个独立舍入的乘积使用 `high >= close`，遇到
# 相等值时会判定失败，因此会把相等值算作违规。这样的检查反映的是自身的算术误差；在本章及你使用的任何调整后
# 价格面板上，它都会如此。
#
# 这一点值得展开说明，因为看似合理的解释可能是错误的。供应商对每个字段分别舍入也会导致排序检查失败，但其幅度
# 足以影响价格——会达到一美分的一部分，而不是一万亿分之一。仅凭计数无法区分这两种情况；读者若只看计数，就
# 会相信别人给出的任一种解释。测量越界幅度才能区分它们，而且只需三行代码。

# %% [markdown]
# <a id="5-liquidity-across-the-groups"></a>
#
# ## 5. 各组之间的流动性
#
# 各组之间的日均成交量相差超过一个数量级。这种差异会影响后续章节中的交易成本假设：交易货币组的轮动策略，
# 不能假定其成交情况与广泛股票组相同。

# %%
by_group_vol = (
    etfs.join(groups.select(["symbol", "group"]), on="symbol", how="left")
    .group_by("group")
    .agg(pl.col("volume").mean().alias("avg_volume"))
    .sort("avg_volume", descending=True)
)

print("=== Average daily volume by group ===")
for row in by_group_vol.iter_rows(named=True):
    print(f"  {row['group']:<24} {row['avg_volume']:>14,.0f} shares/day")

# %%
fig = go.Figure(
    go.Bar(
        x=by_group_vol["avg_volume"].to_list(),
        y=by_group_vol["group"].to_list(),
        orientation="h",
        marker_color=COLORS["copper"],
    )
)
fig.update_layout(
    title="Average daily share volume by group",
    xaxis_title="Shares/day (log scale)",
    xaxis_type="log",
    yaxis=dict(autorange="reversed"),
    height=420,
)
show_plotly_with_alt(
    fig,
    "A horizontal bar chart of average daily share volume by group on a logarithmic axis. "
    "The broad US equity group sits at the far right and the currency group at the far "
    "left, with the rest spread between them.",
)

# %% [markdown]
# 由于成交量差距较大，图表使用对数坐标：从广泛美国股票组到货币组，日均成交量相差超过一个数量级。若对整个
# 资产池统一应用成本或容量假设，至少在其中一端就是错误的。

# %% [markdown]
# <a id="6-price-levels"></a>
#
# ## 6. 价格水平
#
# ETF 价格跨度很大——从个位数到数千美元不等——因此后续分析会比较整个资产池中的*收益*，而不是价格水平。

# %%
latest = etfs.filter(pl.col("timestamp") == full_end)
price_dist = latest.select(
    pl.col("close").min().alias("min_price"),
    pl.col("close").max().alias("max_price"),
    pl.col("close").median().alias("median_price"),
    pl.col("close").mean().alias("mean_price"),
)
print("=== Price distribution (latest date) ===")
price_dist

# %% [markdown]
# <a id="7-loading-a-subset-or-using-the-ml4t-data-library"></a>
#
# ## 7. 加载子集或使用 ml4t-data 程序库
#
# `load_etfs(symbols=[...])` 可将面板筛选为一个子集；`ETFDataManager`（已在 §3 加载）则是由配置驱动的入口，
# 用于 `data/etfs/market/` 下的生产环境下载和刷新工作流。

# %%
spy = load_etfs(symbols=["SPY"])
print(f"SPY via loader: {spy.shape}")

# %%
configured = sum(len(group["symbols"]) for group in etf_mgr.config.tickers.values())
print(f"ETFDataManager loaded from {config_path.relative_to(REPO_ROOT)}")
print(f"  Provider:           {etf_mgr.config.provider}")
print(f"  Date range:         {etf_mgr.config.start} to {etf_mgr.config.end}")
print(f"  Configured symbols: {configured} across {len(etf_mgr.config.tickers)} groups")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **计算收益之前，先确认 `close` 列采用哪种口径。** 这里的收盘价已经过拆股和分红调整，因此无需再次复权。
#   `01_us_equities_eda` 中的股票面板则以不同列名同时提供原始价格和调整后价格，因此两个文件中的 `close`
#   列代表不同含义。
# - **成员逐渐增加并保持稳定的资产池是经过选择的；成员不断增减的资产池则是采集所得。** 同一张逐年计数图在
#   股票面板中揭示了数据采集伪影，在这里则确认了相反的情况；曲线形状可以区分两者。
# - **从两个方向检查面板与生成它的字典。** 配置中有代码却没有价格，以及有价格却没有分组，是原因不同的两类
#   失效；只统计匹配数量会掩盖两者。
# - **检查失败后，应先量化幅度，再解释原因。** 这里的排序违规数量看起来像数据质量问题，实际却是使用 `>=`
#   比较浮点数造成的伪影。如果数量相同但偏差足以影响价格，那才是真正的缺陷。先测量越界幅度，再写出解释。
# - **流动性差异是策略约束，不是数据脚注。** 这里各组的日均成交量相差超过一个数量级，因此在一个组中几乎
#   不产生成本的轮动策略，不能假定在另一个组也能获得同样的成交结果。
#
# **已知局限。** 该资产池是固定的，而且每个成员目前都仍有报价，因此本面板不能说明 ETF 关闭情况——真实的 ETF
# 资产池确实会失去成员，而从这个资产池中选取标的的回测会继承其构建过程引入的幸存者偏差。成交量以股数而非名义
# 金额表示，因此未经换算就无法跨价格水平比较。此外，分组分类来自下载配置，是本仓库作出的选择，并非标准分类法。
#
# **下一步**：`13_data_quality_framework` 会对这些数据集进行系统检查；`15_survivorship_bias_detection` 则会
# 深入分析本 Notebook 用作对照的股票面板。第 6 章会从这个候选资产池中构建交易资产池。
