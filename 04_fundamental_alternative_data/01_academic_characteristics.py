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
# <a id="chen-pelger-zhu-academic-asset-pricing-dataset"></a>
#
# # Chen–Pelger–Zhu 学术资产定价数据集
#
# **第 4 章：基本面与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：§4.1 时点数据管线
#
# <a id="purpose"></a>
#
# ## 目的
#
# 资产定价机器学习研究难以复现，因为底层公司数据通常需要 WRDS 订阅。Chen、Pelger 和 Zhu（2021）公开了他们使用的
# 面板数据，消除了这一障碍：数据包含 50 年的美国股票月度观测，每条观测有 46 项公司特征和下个月的收益，但公司名称
# 和 CRSP 标识符已被移除。本 Notebook 读取该面板，展示其内容，并衡量各项特征与下月收益的关联强度。
#
# 这是 `us_firm_characteristics` 案例研究使用的基准数据集，因此本 Notebook 确定的数据形状、划分边界和标准化约定，
# 都会被该案例研究中的每个模型沿用。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 加载已发布的面板，并统计其历史中每个月覆盖的股票数量；
# - 将 46 项特征归为八个经济类别，并说明每个类别衡量的指标；
# - 检查各项特征的取值范围，确认数据已进行横截面秩正态化；
# - 逐月计算信息系数，即特征与随后一个月收益之间的秩相关，并对训练期内的信息系数取平均；
# - 针对相邻月份之间的序列相关，校正平均值的显著性检验，并衡量校正带来的变化；
# - 说明该面板中的匿名标识符能够支持哪些分析，又无法支持哪些分析。
#
# <a id="cross-references"></a>
#
# ## 前后衔接
#
# - **下游**：第 11 章 `case_studies/us_firm_characteristics/05_linear.py`、第 12 章 `06_gbm.py`；
# - **相关内容**：第 14 章 `case_studies/us_firm_characteristics/08_latent_factors.py`；
# - **综合分析**：`case_studies/us_firm_characteristics/10_model_analysis.py`。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# 运行前下载数据：
# ```bash
# python data/equities/firm_characteristics/download.py
# ```
#
# <a id="data-source"></a>
#
# ## 数据来源
#
# | 属性 | 值 |
# |-----------|-------|
# | **论文** | "Deep Learning in Asset Pricing"（Chen、Pelger、Zhu，2021） |
# | **代码仓库** | https://github.com/jasonzy121/Deep_Learning_Asset_Pricing |
# | **特征** | 46 项公司特征，每月进行秩正态化 |
# | **收益** | 下月超额收益，保持原始尺度 |
# | **时间范围** | 1967 年 1 月至 2016 年 12 月 |
# | **标识符** | 匿名数组位置；每个数据划分分别编号 |
#
# <a id="data-construction-from-paper-section-iiia"></a>
#
# ## 数据构造（论文第 III.A 节）
#
# <a id="stock-universe"></a>
#
# ### 股票范围
# - 来源：CRSP 上的全部证券；
# - 仅纳入 46 项特征全部可用的股票；
# - 这一要求主要排除了缺少数据的小市值股票；
# - 面板在典型月份覆盖约 2,000 只股票。
#
# <a id="46-firm-characteristics"></a>
#
# ### 46 个公司特征
# 特征来源包括：
# 1. Kenneth French Data Library
# 2. Freyberger, Neuhierl, and Weber (2020)
#
# **类别**（参见论文表 A.II；本 Notebook 将其分为以下几组）：
# - **估值**：BEME, E2P, S2P, CF2P, D2P, A2ME, Q
# - **盈利能力**：ROA, ROE, PROF, OP, PM, PCM, NI, RNA
# - **投资**：Investment, NOA, OA, AC, AT, D2A
# - **动量/过去收益**：r2_1, r12_2, r12_7, r36_13, ST_REV, LT_Rev, Rel2High
# - **风险**：Beta, MktBeta, IdioVol, Variance, Resid_Var
# - **流动性/规模**：LME, LTurnover, Spread, SUV
# - **杠杆**：Lev, OL, FC2Y, C, CF, DPI2A
# - **其他**：ATO, CTO, SGA2S
#
# **构造方式**：
# - 年度变量：每年 6 月末更新，遵循 Fama–French 惯例；
# - 月度变量：每月月末更新，供下一个月使用；
# - 所有变量均来自 CRSP/Compustat 会计数据或 CRSP 过去收益。
#
# <a id="macroeconomic-companion-series"></a>
#
# ### 宏观经济配套序列
# 论文将公司面板与 178 条宏观经济时间序列配套使用：其中 124 条来自 FRED-MD 数据库（McCracken 和 Ng，2016），
# 46 条是公司特征的横截面中位数，另有 8 项来自 Welch 和 Goyal（2007）的股权溢价预测变量。第 14 章的条件模型，
# 例如随机贴现因子 GAN，会将这些序列作为状态变量。它们与公司面板分开发布；请从论文仓库获取，并按 `timestamp` 连接。
#
# <a id="cross-sectional-rank-normalization"></a>
#
# ### 横截面秩正态化
# 按照 Kelly、Pruitt 和 Su（2019）以及 Kozak、Nagel 和 Santosh（2020）的方法，每个月内对所有股票的各项特征排序，
# 再将秩映射到以下区间：
# $\left[-\frac{1}{2}, +\frac{1}{2}\right]$。这一处理有两个重要后果。首先，无论原始单位是什么，每项特征都会处于
# 相同范围内；因此，市净率和换手率可以在同一尺度上进入模型。其次，秩变换只保留排序信息，因此极端原始值会变成
# 极端秩，而不会保留极端数值，从而限制单只股票对拟合系数的影响。
#
# <a id="key-concepts"></a>
#
# ## 核心概念
#
# - **信息系数（IC）**：在单个月份的横截面内，特征与随后一个月收益之间的秩相关，是衡量单一信号排序股票能力的常用指标；
# - **超额收益**：扣除无风险利率后的收益。`ret` 列保存下个月的超额收益，是本 Notebook 中所有模型的预测目标；
# - **匿名标识符**：`symbol` 列表示公司在作者发布数组中的位置，用来代替被移除名称的公司。它只能关联同一数据划分内
#   同一公司的跨月观测，不能用于其他用途。
#
# ---

# %%
"""Chen-Pelger-Zhu 学术资产定价数据集：探索匿名化公司特征，供机器学习基准比较使用。"""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from data import load_firm_characteristics
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, show_plotly_with_alt

# 导入 utils.style 会在全仓库注册并启用 ML4T Plotly 模板（调色板、网格线和字体）；下方的 px/go 图形会继承该配色。

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖参数。
SEED = 42
# 面板的标签是随后一个月的收益，因此连续月份的 IC 使用的收益互不重叠。下方 HAC 滞后阶数的选择会据此处理。
LABEL_HORIZON_MONTHS = 1
# 两项特征的相关系数绝对值达到此水平时，将其视为冗余。该阈值用于第 3 节列出特征对，并不参与模型拟合；降低阈值只会
# 扩大列表，不会改变任何拟合结果。
REDUNDANCY_THRESHOLD = 0.5

# %%
set_global_seeds(SEED)

# %% [markdown]
# ---
#
# <a id="section-1-what-is-in-the-panel"></a>
#
# ## 第 1 节：面板包含哪些内容
#
# 发布文件每行对应一只股票在一个月的观测。除 46 项特征外，还包含 `ret`（下个月的超额收益）、`split`（作者标注的
# 训练集/验证集/测试集标签）和 `symbol`（匿名整数标识符）。

# %%
df = load_firm_characteristics(split="all")

ID_COLS = ["symbol", "timestamp", "ret", "split"]
feature_cols = [c for c in df.columns if c not in ID_COLS]

print(f"Rows: {len(df):,}")
print(f"Characteristics: {len(feature_cols)}")
print(f"Distinct anonymous identifiers: {df['symbol'].n_unique():,}")

# %% [markdown]
# 作者按日期而非随机方式划分历史数据，这样才能尊重时间顺序：模型在最早的年份拟合，在中间年份调参，并在最近的年份
# 评估。下方边界直接从文件读取，而非预先假定，因为本 Notebook 的每张图都会标出这些边界。

# %%
split_bounds = (
    df.group_by("split")
    .agg(
        pl.col("timestamp").min().alias("start"),
        pl.col("timestamp").max().alias("end"),
        pl.len().alias("n_obs"),
        pl.col("symbol").n_unique().alias("n_stocks"),
    )
    .sort("start")
)
split_bounds

# %% [markdown]
# <a id="what-the-identifier-is-and-how-far-it-reaches"></a>
#
# ### 标识符是什么，其作用范围有多大
#
# 作者将每个数据划分单独发布为一个数组，其第二个轴对应公司。在一个划分内，公司在该轴上的位置保持不变；`download.py`
# 将这个位置写入 `symbol`。三个数组之间没有公开映射，因此训练数组中的某个位置与测试数组中的相同位置不一定对应同一
# 公司；加载器将三个划分的编号分别增加一百万，以避免误连接。
#
# 这种标识符的用途可以量化。如果 `symbol` 只是行号而非公司标识，每个值就只会出现一次。统计训练集划分中每个标识符
# 出现的月份数，就能看出它实际代表什么。

# %%
months_per_symbol = (
    df.filter(pl.col("split") == "train").group_by("symbol").agg(pl.len().alias("months"))
)
n_train_months = df.filter(pl.col("split") == "train")["timestamp"].n_unique()

print(f"Months in the training split: {n_train_months}")
print(f"Identifiers in the training split: {len(months_per_symbol):,}")
print(f"Median months per identifier: {months_per_symbol['months'].median():.0f}")
print(f"Longest history: {months_per_symbol['months'].max()} months")
print(
    f"Share appearing in at least a year of months: {(months_per_symbol['months'] >= 12).mean():.1%}"
)

# %% [markdown]
# <a id="how-wide-is-the-cross-section"></a>
#
# ### 横截面有多宽？
#
# 每个月可用的股票数量决定了当月横截面统计量的可信程度；这一数量在 50 年间变化很大。竖线标出上文读取的两个数据
# 划分边界。

# %%
monthly_counts = df.group_by("timestamp").len().sort("timestamp")

valid_start = split_bounds.filter(pl.col("split") == "valid")["start"].item()
test_start = split_bounds.filter(pl.col("split") == "test")["start"].item()

fig = px.line(
    monthly_counts.to_pandas(),
    x="timestamp",
    y="len",
    title="Coverage rises through the 1990s, peaks in the mid-2000s, then thins",
    labels={"len": "Stocks in the cross-section", "timestamp": "Month"},
    color_discrete_sequence=[COLORS["blue"]],
)
for boundary, label in [(valid_start, "Validation"), (test_start, "Test")]:
    fig.add_vline(x=boundary, line_dash="dash", line_color=COLORS["neutral"])
    fig.add_annotation(
        x=boundary,
        y=1.0,
        yref="paper",
        yanchor="bottom",
        text=label,
        showarrow=False,
        font=dict(color=COLORS["neutral"]),
    )
show_plotly_with_alt(
    fig,
    "Line chart of the number of stocks in each monthly cross-section from 1967 to 2016, rising from about four hundred to a peak near two thousand eight hundred in the mid-2000s and easing to about nineteen hundred by the end. Two dashed vertical rules mark the validation and test split boundaries.",
)

# %% [markdown]
# ---
#
# <a id="section-2-the-characteristic-taxonomy"></a>
#
# ## 第 2 节：特征分类体系
#
# 46 列特征并不代表 46 个彼此独立的概念，而是分为八组，每组从不同角度衡量一种经济量：公司相对于账面价值有多便宜、
# 盈利能力如何、资产规模增长多快、近期价格如何变动、波动程度多大、交易是否便利、负债多少，以及资产转化为销售额的
# 效率。分组后，第 3 节的相关结构和第 4 节的信息系数更容易解读。

# %%
CHARACTERISTIC_CATEGORIES = {
    "Valuation": ["BEME", "E2P", "S2P", "CF2P", "D2P", "A2ME", "Q"],
    "Profitability": ["ROA", "ROE", "PROF", "OP", "PM", "PCM", "NI", "RNA"],
    "Investment": ["Investment", "NOA", "OA", "AC", "AT", "D2A"],
    "Momentum": ["r2_1", "r12_2", "r12_7", "r36_13", "ST_REV", "LT_Rev", "Rel2High"],
    "Risk": ["Beta", "MktBeta", "IdioVol", "Variance", "Resid_Var"],
    "Liquidity/Size": ["LME", "LTurnover", "Spread", "SUV"],
    "Leverage": ["Lev", "OL", "FC2Y", "C", "CF", "DPI2A"],
    "Other": ["ATO", "CTO", "SGA2S"],
}

CATEGORY_OF = {
    feature: category
    for category, features in CHARACTERISTIC_CATEGORIES.items()
    for feature in features
}

assert set(CATEGORY_OF) == set(feature_cols), "every characteristic belongs to exactly one group"

for category, features in CHARACTERISTIC_CATEGORIES.items():
    print(f"{category} ({len(features)}): {', '.join(features)}")

# %% [markdown]
# <a id="checking-that-the-ranks-were-applied"></a>
#
# ### 检查是否应用了秩正态化
#
# 前言所述的标准化带来一项可通过数据检验的主张：每项特征在每个月都处于相同的有界范围内。这里检查面板中 46 列各自
# 达到的最小值和最大值。该检查也能确认数据没有缺失；这很重要，因为作者只纳入特征完整的股票。

# %%
lowest = min(df.select(feature_cols).min().row(0))
highest = max(df.select(feature_cols).max().row(0))
print(f"Lowest value reached by any characteristic: {lowest:.3f}")
print(f"Highest value reached by any characteristic: {highest:.3f}")
print(f"Characteristics checked: {len(feature_cols)}")
print(f"Missing values among them: {df.select(feature_cols).null_count().to_numpy().sum()}")

# %% [markdown]
# 秩值落在区间内，不代表它们会均匀填满整个区间。若许多股票在某项特征上的取值相同，秩变换会把它们堆在同一个位置，
# 并在其他位置留下空档；此时该特征所含信息会少于其取值范围所暗示的程度。并列值取决于原始变量，因此必须逐项测量，
# 不能只根据变换步骤推断。将区间切成十个等宽箱，并比较最满和最空的箱，可为每项特征得到一个数值：数值为 1 表示各箱
# 一样满，越高于 1，表示取值越集中。

# %%
DECILE_EDGES = np.linspace(-0.5, 0.5, 11)
fill_ratios = {
    feature: (lambda counts: counts.max() / counts.min())(
        np.histogram(df[feature].to_numpy(), bins=DECILE_EDGES)[0]
    )
    for feature in feature_cols
}
least_even = max(fill_ratios, key=fill_ratios.get)
print(f"Least evenly filled characteristic: {least_even}")
print(f"Its fullest bin against its emptiest: {fill_ratios[least_even]:.4f}")

# %% [markdown]
# 该指标覆盖全部 46 项特征；直方图展示其中一项，使读者能看到数值所反映的均匀程度，并在自己的数据中识别这种形态。

# %%
fig = px.histogram(
    df.select("BEME").to_pandas(),
    x="BEME",
    nbins=100,
    color_discrete_sequence=[COLORS["blue"]],
    title="Ranking spreads a characteristic evenly across the interval",
    labels={"BEME": "BEME (book-to-market, cross-sectionally ranked)", "count": "Stock-months"},
)
show_plotly_with_alt(
    fig,
    "Histogram of every stock-month of the cross-sectionally ranked book-to-market characteristic, flat across the whole interval from minus one-half to plus one-half.",
)

# %% [markdown]
# ---
#
# <a id="section-3-correlation-structure"></a>
#
# ## 第 3 节：相关结构
#
# 基于重叠会计输入构造的特征会共同变化。例如，不同窗口的两种波动率指标，或分母相同的两种估值比率，可能包含大量
# 相同信息；若同时放入线性模型，模型会任意分配它们的系数。先衡量冗余程度，才能判断后续模型是否需要处理这一问题。
#
# 由于每个月都单独进行标准化，把所有股票-月份观测合并后计算相关性，衡量的是特征在横截面内如何共同变化。这才是此处
# 关注的问题，而不是它们的水平在几十年间如何漂移。

# %%
corr_matrix = np.corrcoef(df.select(feature_cols).to_numpy(), rowvar=False)

fig = go.Figure(
    data=go.Heatmap(
        z=corr_matrix,
        x=feature_cols,
        y=feature_cols,
        colorscale=[
            [0.0, ml4t_diverging()[0]],
            [0.5, ml4t_diverging()[1]],
            [1.0, ml4t_diverging()[2]],
        ],
        zmid=0,
        zmin=-1,
        zmax=1,
        colorbar=dict(title="Correlation"),
    )
)
fig.update_layout(
    title="Characteristics form correlated blocks, so the 46 are far from independent",
    width=1000,
    height=900,
    xaxis_tickangle=-45,
)
show_plotly_with_alt(
    fig,
    "Correlation heatmap of the 46 firm characteristics on a diverging scale fixed between minus one and one, showing square blocks of high correlation along the diagonal where characteristics built from the same accounting inputs group together.",
)

# %% [markdown]
# 将热力图中的相关区块整理成列表后更便于使用。下方列出相关性达到参数单元中设定的冗余阈值的特征对，并按相关性从高
# 到低排序。

# %%
upper = np.triu_indices_from(corr_matrix, k=1)
redundant_pairs = (
    pl.DataFrame(
        {
            "feature_1": [feature_cols[i] for i in upper[0]],
            "feature_2": [feature_cols[j] for j in upper[1]],
            "correlation": corr_matrix[upper],
        }
    )
    .filter(pl.col("correlation").abs() >= REDUNDANCY_THRESHOLD)
    .sort("correlation", descending=True)
)
print(f"Pairs at or above |{REDUNDANCY_THRESHOLD}|: {len(redundant_pairs)}")
redundant_pairs

# %% [markdown]
# ---
#
# <a id="section-4-how-each-characteristic-relates-to-next-month-returns"></a>
#
# ## 第 4 节：各项特征与下月收益的关系
#
# 信息系数逐月回答一个问题：若按某项特征给横截面中的所有股票排序，这个排序与之后实现的收益排序有多一致？秩相关是
# 合适的度量，因为特征经过秩变换后只有排序有意义，而且单个极端收益只会让统计量变化一个秩，而不会按其完整幅度起作用。
# 对月度信息系数取平均，就得到该特征的平均排序能力，这也是 Fama–MacBeth 方法的基本思路。
#
# **本节所有计算都只使用训练集。** 按特征预测收益的表现对特征排序，本身就是一种选择；若在验证集和测试集年份上做这项
# 选择，就会把这些年份的信息泄漏到之后所有基于该排序构建的模型中，包括第 11、12 章拟合的模型。面板附有数据划分标签，
# 因此可以在这里明确划定这条边界。

# %%
train = df.filter(pl.col("split") == "train")
train_returns = train.select("symbol", "timestamp", pl.col("ret").alias("forward_return"))

print(f"Training months: {train['timestamp'].n_unique()}")
print(f"Training rows: {len(train):,}")

# %% [markdown]
# <a id="the-two-significance-tests-and-why-they-differ"></a>
#
# ### 两种显著性检验及其差异
#
# 月度 IC 平均值的 t 统计量，是用该平均值除以均值标准误得到的；按此方式计算标准误，等于假设每个月都是独立抽样。
# 但月份并不独立：缓慢变化的共同因子会使某项特征连续一段时间受到偏好或不受偏好，因此一串正 IC 后继续出现正 IC 的
# 概率高于随机情况下的概率。Newey 和 West 提出的估计量根据这种序列相关扩大标准误，滞后窗口则根据序列长度选择。
#
# `compute_ic_hac_stats` 同时报告校正和未校正的 t 统计量，因此两者的差异可以直接看到，而不是只靠文字断言。

# %%
ic_rows = []
for feature in feature_cols:
    ic_series = cross_sectional_ic_series(
        train.select("symbol", "timestamp", pl.col(feature).alias("prediction")),
        train_returns,
        date_col="timestamp",
        entity_col="symbol",
        method="spearman",
    )
    stats = compute_ic_hac_stats(ic_series, ic_col="ic", label_horizon=LABEL_HORIZON_MONTHS)
    ic_rows.append(
        {
            "feature": feature,
            "category": CATEGORY_OF[feature],
            "IC": stats["mean_ic"],
            "t_stat_HAC": stats["t_stat"],
            "t_stat_naive": stats["naive_t_stat"],
            "hac_lags": stats["effective_lags"],
        }
    )

ic_df = pl.DataFrame(ic_rows).sort("IC", descending=True)
ic_df

# %% [markdown]
# 按上文顺序绘制后，IC 图同时显示两点：最大 IC 的绝对值也很小；而且排在区间两端的特征，正是因子文献中预期会出现在
# 那些位置的特征。

# %%
fig = px.bar(
    ic_df.with_columns(
        pl.when(pl.col("IC") > 0)
        .then(pl.lit("Ranks with the return"))
        .otherwise(pl.lit("Ranks against the return"))
        .alias("Direction")
    ).to_pandas(),
    x="feature",
    y="IC",
    color="Direction",
    color_discrete_map={
        "Ranks with the return": COLORS["blue"],
        "Ranks against the return": COLORS["copper"],
    },
    category_orders={"Direction": ["Ranks with the return", "Ranks against the return"]},
    title="No single characteristic carries a large information coefficient",
    labels={
        "IC": "Mean monthly rank correlation with next-month return",
        "feature": "Characteristic",
    },
)
fig.update_layout(xaxis_tickangle=-45, height=520)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
show_plotly_with_alt(
    fig,
    "Bar chart of each characteristic's mean monthly rank correlation with the next month's return, sorted from most positive to most negative and coloured by sign. Every bar is small in absolute terms, with momentum and value at the positive end and volatility and short-term reversal at the negative one.",
)

# %% [markdown]
# 序列相关校正带来的变化值得直接查看。下方每个点代表一项特征，横纵坐标分别是校正前和校正后的 t 统计量。位于对角线
# 上的点不受校正影响；被拉向水平中心线的点，其显著性因校正而降低。虚线标出常用的两倍标准误阈值，因此若某个点在校正
# 后落在两线之间，就未通过该检验。

# %%
t_limit = float(np.ceil(max(ic_df["t_stat_naive"].abs().max(), ic_df["t_stat_HAC"].abs().max())))
fig = px.scatter(
    ic_df.to_pandas(),
    x="t_stat_naive",
    y="t_stat_HAC",
    hover_name="feature",
    color_discrete_sequence=[COLORS["blue"]],
    title="Correcting for month-to-month persistence moves t-statistics both ways",
    labels={
        "t_stat_naive": "t-statistic assuming independent months",
        "t_stat_HAC": "t-statistic with Newey-West correction",
    },
)
fig.add_shape(
    type="line",
    x0=-t_limit,
    y0=-t_limit,
    x1=t_limit,
    y1=t_limit,
    line=dict(color=COLORS["neutral"], dash="dash"),
)
for threshold in (-2, 2):
    fig.add_hline(y=threshold, line_dash="dot", line_color=COLORS["neutral"])
fig.update_layout(height=520)
show_plotly_with_alt(
    fig,
    "Scatter of each characteristic's Newey-West-corrected t-statistic against its uncorrected one, with a dashed diagonal for equality and dotted rules at plus and minus two. Points lie close to the diagonal and fall on both sides of it.",
)

# %% [markdown]
# ---
#
# <a id="section-5-the-return-distribution"></a>
#
# ## 第 5 节：收益分布
#
# 特征经过了秩变换，`ret` 则没有。它保持原始尺度，因为对它的预测必须能够解读为收益；这样，在该面板上拟合的
# 模型所用损失函数才对应一个经济量。
#
# 月度股票收益的尾部远厚于正态分布；在本样本的后几十年中，尾部还进一步变厚。下表列出矩统计量，下图展示分布形态。

# %%
return_stats = df.group_by("split").agg(
    pl.col("ret").mean().alias("mean"),
    pl.col("ret").std().alias("std"),
    pl.col("ret").min().alias("min"),
    pl.col("ret").max().alias("max"),
    pl.col("ret").quantile(0.25).alias("q25"),
    pl.col("ret").quantile(0.75).alias("q75"),
)
return_stats.sort("split")

# %% [markdown]
# 下方直方图绘制的是密度而非计数，因为三个数据划分的行数差异很大；若使用原始计数，比较的会是样本规模而非分布形状。
# 横轴截断在正负 60%：面板中的最大收益远超这一范围，若全部纳入图中，每个柱子都会被压缩成一个尖峰。完整取值范围见
# 上表中的 `max` 列。

# %%
fig = px.histogram(
    df.select("ret", "split").to_pandas(),
    x="ret",
    color="split",
    histnorm="probability density",
    nbins=120,
    range_x=[-0.6, 0.6],
    category_orders={"split": ["train", "valid", "test"]},
    color_discrete_sequence=[COLORS["blue"], COLORS["amber"], COLORS["copper"]],
    title="Next-month returns are more dispersed in the later splits",
    labels={"ret": "Next-month excess return (clipped at +/-60%)", "split": "Split"},
    opacity=0.6,
    barmode="overlay",
)
show_plotly_with_alt(
    fig,
    "Overlaid density histograms of next-month excess returns for the training, validation and test splits, clipped to plus and minus sixty percent. The later splits are visibly wider and lower-peaked than the training split.",
)

# %% [markdown]
# ---
#
# <a id="section-6-what-this-panel-supports"></a>
#
# ## 第 6 节：该面板能够支持哪些分析
#
# 匿名化决定了这份数据能够回答哪些问题。在一个数据划分内，同一标识符会逐月对应同一家公司，因此可以进行所有依赖公司
# 自身历史的分析：固定效应、单家公司时间序列，或跨月持有并再平衡的投资组合。`case_studies/us_firm_characteristics/11_backtest.py`
# 就采用最后一种方式：根据模型对每个月横截面的预测排序，为排名靠前和靠后的股票配置权重，并复利计算这些权重获得的
# 实际超额收益。基于收益的回测需要权重和已实现收益，而这两者都包含在此面板中。
#
# 不同数据划分边界两侧的标识符无法比较。数据档案没有发布三个数组之间的映射，因此无法将某个位置从训练年份延续到测试
# 年份，也无法基于完整 50 年数据端到端模拟策略。
#
# 这份面板缺少价格，因此无法按货币市值给投资组合加权，也没有价差或深度可用于计算交易成本，无法判断建仓需要多少成本。
# 提供价格的案例研究用于衡量执行和成本；这份面板支持的是预测，以及由预测推导出的无摩擦投资组合收益。
#
# 在这些限制内，这份面板是比较不同模型家族的最佳基准，因为数据完全一致：每个模型都使用相同的 46 项输入、相同的目标
# 和相同的按日期顺序划分。这样，测得的准确率差异来自模型本身，而不是数据集不同。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. 横截面秩正态化使每项特征在每个月都处于相同的有界尺度，消除了单位差异，也限制了单个极端观测的影响。但它同时
#    丢弃了原始水平信息，因此无法用此面板判断某一年整个市场估值有多高或多低。
# 2. 多项特征由相同的会计输入构造，因此会形成相关的特征组。若用全部 46 项特征拟合未正则化线性模型，组内系数会被
#    任意分配；常见处理方法是正则化和树集成，第 11、12 章都会在该面板上应用这两种方法。
# 3. 单项特征的信息系数绝对值通常较小。这是横截面股票信号的常见情况，也说明案例研究要联合使用全部 46 项特征建模，
#    而不是单独交易其中任何一项。
# 4. 月度 IC 序列存在序列相关，因为某项特征的表现会在一段时间内持续受到偏好或不受偏好。如果把月份视为相互独立，
#    再对月度 IC 的平均值做检验，会夸大显著性。应报告经过 Newey–West 校正的统计量，并在下结论前检查校正使统计量
#    变化了多少。
# 5. 只在训练集划分上评估特征并非形式要求。若用整个历史计算排序，就已经读入测试年份的信息；基于该排序构建的模型
#    也会继承这部分泄漏。
#
# **已知局限**：面板不包含价格和公司名称；三个数据划分中的标识符无法相互比较；此外，要求 46 项特征全部可用会使样本
# 偏向小市值股票占比较低的范围，因此覆盖范围并非 CRSP 的随机样本。
#
# **后续内容**：`case_studies/us_firm_characteristics/` 将在此面板上拟合线性模型、树模型和神经网络模型。
