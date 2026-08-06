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
# # Chen–Pelger–Zhu 学术资产定价数据集
#
# **第 4 章：基本面与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：§4.1 Point-in-Time 数据管线
#
# ## 目的
#
# 本 notebook 介绍 Chen–Pelger–Zhu（2020）学术数据集。该数据集为比较机器学习资产
# 定价模型提供了标准化基准，包含约 120 万个 stock-month 观测和 46 个公司特征。
# 数据已经匿名化，无需 WRDS 权限即可开展可复现研究。
#
# ## 学习目标
#
# 完成本节后，你将能够：
# - 加载并探索 Chen–Pelger–Zhu 学术数据集；
# - 理解 46 个公司特征及其分类；
# - 识别对特征所做的横截面 rank normalization；
# - 理解 train/valid/test 的划分方法；
# - 了解该数据集的局限：没有 asset ID，因此无法进行回测。
#
# ## 前后衔接
#
# - **下游**：第 11 章 `case_studies/us_firm_characteristics/05_linear.py`、第 12 章 `06_gbm.py`；
# - **相关内容**：第 14 章 `case_studies/us_firm_characteristics/08_latent_factors.py`；
# - **综合分析**：`case_studies/us_firm_characteristics/10_model_analysis.py`。
#
# ## 前置条件
#
# 运行前下载数据：
# ```bash
# python data/equities/firm_characteristics/download.py
# ```
#
# ## 数据来源
#
# | 属性 | 内容 |
# |------|------|
# | **论文** | Chen, Pelger, Zhu (2021), *Deep Learning in Asset Pricing* |
# | 代码仓库 | https://github.com/jasonzy121/Deep_Learning_Asset_Pricing |
# | 观测 | 约 120 万个 stock-month |
# | 特征 | 46 个经横截面 rank normalization 的公司特征 |
# | 收益 | 下一月原始超额收益，未归一化 |
# | 样本期 | 1967–2016 |
# | 证券标识 | **无**，完全匿名化 |
#
# ## 数据构造（论文第 III.A 节）
#
# ### 股票池
# - 来源：CRSP 中的全部证券，约 31,000 只股票；
# - 只纳入 46 个特征全部可用的股票；
# - 这一筛选主要剔除了存在缺失数据的小盘股；
# - 发布的数据集平均每月约有 2,000 只股票。
#
# ### 46 个公司特征
# 特征来源包括：
# 1. Kenneth French Data Library
# 2. Freyberger, Neuhierl, and Weber (2020)
#
# **分类**（参见论文表 A.II；本 notebook 按以下类别分组）：
# - **估值**：BEME、E2P、S2P、CF2P、D2P、A2ME、Q；
# - **盈利能力**：ROA、ROE、PROF、OP、PM、PCM、NI、RNA；
# - **投资**：Investment、NOA、OA、AC、AT、D2A；
# - **动量 / 历史收益**：r2_1、r12_2、r12_7、r36_13、ST_REV、LT_Rev、Rel2High；
# - **风险**：Beta、MktBeta、IdioVol、Variance、Resid_Var；
# - **流动性 / 规模**：LME、LTurnover、Spread、SUV；
# - **杠杆**：Lev、OL、FC2Y、C、CF、DPI2A；
# - **其他**：ATO、CTO、SGA2S。
#
# **构造方法**：
# - 年度变量按 Fama–French 惯例在 6 月末更新；
# - 月度变量在月末更新，并用于下一月预测；
# - 所有变量均来自 CRSP/Compustat 会计数据或 CRSP 历史收益。
#
# ### 178 个宏观时间序列
# 1. FRED-MD 数据库中的 124 个序列（McCracken and Ng，2016）；
# 2. 46 个公司特征的横截面中位数；
# 3. Welch and Goyal（2007）的 8 个 equity premium predictor。
#
# ### 横截面 Rank Normalization
# 按照 Kelly, Pruitt, Su（2019）以及 Kozak, Nagel, Santosh（2020）的方法：
# - 每个月分别对各特征做横截面排序；
# - 转换为 $[-0.5,+0.5]$ 区间内的分位数；
# - 统一不同特征的尺度，并减弱异常值的影响。
#
# ## 核心概念
#
# - **横截面 rank normalization**：每月把特征缩放至 $[-0.5,+0.5]$；
# - **下一月收益预测**：`ret` 是需要预测的原始超额收益，不做归一化；
# - **无 asset ID**：无法沿时间跟踪单只股票。
#
# ---

# %%
"""检查 Chen–Pelger–Zhu 匿名公司特征数据及其时间划分。"""

import warnings

warnings.filterwarnings("ignore")

from datetime import datetime

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import statsmodels.api as sm

from data import load_firm_characteristics
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
# 默认参数；CI 可由 Papermill 覆盖。
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# ---
#
# ## 第 1 节：数据概览
#
# Chen–Pelger–Zhu 数据集为比较机器学习收益预测方法提供了干净、标准化的基准。
# 所有特征均按月进行横截面 rank normalization，从而消除尺度差异并减弱异常值影响。

# %%
# 加载含 split 标签的完整数据。
df = load_firm_characteristics(split="all")

print(f"Total observations: {len(df):,}")
print(f"Columns: {len(df.columns)}")
df.columns

# %%
# 检查各 split 的日期范围和观测数。
date_stats = df.group_by("split").agg(
    pl.col("timestamp").min().alias("start"),
    pl.col("timestamp").max().alias("end"),
    pl.len().alias("n_obs"),
)
date_stats.sort("start")

# %%
# 每月观测数
monthly_counts = (
    df.group_by("timestamp")
    .len()
    .sort("timestamp")
    .with_columns(
        pl.col("timestamp").dt.year().alias("year"),
    )
)

print("\nObservations per month:")
print(f"  Min: {monthly_counts['len'].min()}")
print(f"  Max: {monthly_counts['len'].max()}")
print(f"  Mean: {monthly_counts['len'].mean():.0f}")

# 绘制观测数的时间序列
fig = px.line(
    monthly_counts.to_pandas(),
    x="timestamp",
    y="len",
    title="Coverage Grew from ~430 Stocks in 1967 to ~2,800 in 2016",
    labels={"len": "Stock Count", "timestamp": "Date"},
)
# 添加 split 边界竖线；不使用 annotation_text，以避免 datetime bug
fig.add_vline(x=datetime(1990, 1, 1), line_dash="dash", line_color="red")
fig.add_vline(x=datetime(2000, 1, 1), line_dash="dash", line_color="green")
# 单独添加标注
fig.add_annotation(
    x=datetime(1990, 1, 1), y=2800, text="Valid", showarrow=False, font=dict(color="red")
)
fig.add_annotation(
    x=datetime(2000, 1, 1), y=2800, text="Test", showarrow=False, font=dict(color="green")
)
fig.show()

# %% [markdown]
# ---
#
# ## 第 2 节：特征分类
#
# 46 个公司特征分属多个类别，刻画股票行为的不同维度，包括 valuation、profitability、
# investment、momentum、risk 和市场指标。
#
# 所有特征均按月进行横截面 rank normalization，取值范围为 $[-0.5,+0.5]$。

# %%
# 定义教学用特征分组。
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

# 输出分组汇总。
print("Characteristic Categories:")
print("=" * 60)
total = 0
for category, features in CHARACTERISTIC_CATEGORIES.items():
    print(f"\n{category} ({len(features)} features):")
    print(f"  {', '.join(features)}")
    total += len(features)
print(f"\nTotal: {total} characteristics")

# %%
# 检查特征分布是否符合发布数据的 rank normalization 口径。
feature_cols = [c for c in df.columns if c not in ["timestamp", "ret", "split"]]

# 用 Polars 一次计算示例特征的描述统计量。
sample_features = feature_cols[:10]
stats_df = df.select(sample_features).describe()
stats_df.filter(pl.col("statistic").is_in(["min", "max", "mean", "std"]))

# %% [markdown]
# ---
#
# ## 第 3 节：相关结构
#
# 理解不同特征之间的相关性，有助于识别冗余特征并理解数据中的因子结构。

# %%
# 计算特征 Pearson 相关矩阵。
corr_data = df.select(feature_cols).to_numpy()
corr_matrix = np.corrcoef(corr_data, rowvar=False)

# 列出绝对相关系数高于 0.5 的特征对。
high_corr_pairs = []
for i in range(len(feature_cols)):
    for j in range(i + 1, len(feature_cols)):
        if abs(corr_matrix[i, j]) > 0.5:
            high_corr_pairs.append(
                {
                    "feature_1": feature_cols[i],
                    "feature_2": feature_cols[j],
                    "correlation": corr_matrix[i, j],
                }
            )

high_corr_df = pl.DataFrame(high_corr_pairs).sort("correlation", descending=True)
high_corr_df

# %%
# 相关性热力图
fig = go.Figure(
    data=go.Heatmap(
        z=corr_matrix,
        x=feature_cols,
        y=feature_cols,
        colorscale="RdBu",
        zmid=0,
        zmin=-1,
        zmax=1,
    )
)
fig.update_layout(
    title="Valuation and Volatility Form the Densest Correlation Clusters",
    width=1000,
    height=900,
    xaxis_tickangle=-45,
)
fig.show()

# %% [markdown]
# ---
#
# ## 第 4 节：预测关系
#
# 核心问题是：公司特征与下一月收益之间存在什么关系？Information Coefficient（IC）
# 衡量每个特征的预测能力。

# %% [markdown]
# 本节每个月计算一个横截面 IC，再跨月取平均，采用 Fama–MacBeth 模板。直接对该序列
# 计算 t 统计量，会假设月度 IC 独立同分布；但相邻月份共享变化缓慢的共同因子，因此会
# 产生自相关。报告的显著性检验对月度 IC 时间序列使用 Newey–West（HAC）标准误，
# 同时保留 i.i.d. t 统计量以供比较。

# %%
# 第 1 步：逐月计算每个特征与收益的 IC
monthly_ics = (
    df.group_by("timestamp")
    .agg([pl.corr(col, "ret").alias(col) for col in feature_cols])
    .drop("timestamp")
)

# 第 2 步：跨月计算平均 IC、i.i.d. t 统计量和 Newey–West HAC t 统计量
n_months = len(monthly_ics)
# Newey–West lag 选择：floor(4 * (T/100)^(2/9))；对当前长度的月度序列约为 6。
# 为保守处理因子收益中的年度周期，使用 12。
nw_maxlags = 12
ic_stats = []
for col in feature_cols:
    ic_values = monthly_ics[col].to_numpy()
    ic_values = ic_values[~np.isnan(ic_values)]  # 特征为常数的月份
    mean_ic = float(np.mean(ic_values))
    std_ic = float(np.std(ic_values, ddof=1))
    t_stat_iid = mean_ic / (std_ic / np.sqrt(len(ic_values)))
    # HAC t 统计量：将 IC_t 对常数项回归，并使用 Newey–West 协方差。
    nw = sm.OLS(ic_values, np.ones(len(ic_values))).fit(
        cov_type="HAC", cov_kwds={"maxlags": nw_maxlags}
    )
    t_stat_nw = float(nw.tvalues[0])
    ic_stats.append(
        {
            "feature": col,
            "IC": mean_ic,
            "IC_std": std_ic,
            "t_stat_iid": t_stat_iid,
            "t_stat_NW": t_stat_nw,
            "abs_IC": abs(mean_ic),
        }
    )

ic_df = pl.DataFrame(ic_stats).sort("IC", descending=True)

print(
    f"Cross-sectional IC across {n_months} monthly cross-sections "
    f"(|t_NW| > 2 ≈ significant; Newey-West with {nw_maxlags} lags):"
)
ic_df

# %%
# 按类别可视化 IC
ic_with_category = []
for row in ic_df.iter_rows(named=True):
    category = "Other"
    for cat, features in CHARACTERISTIC_CATEGORIES.items():
        if row["feature"] in features:
            category = cat
            break
    ic_with_category.append({**row, "category": category})

ic_cat_df = pl.DataFrame(ic_with_category)

fig = px.bar(
    ic_cat_df.to_pandas(),
    x="feature",
    y="IC",
    color="category",
    title="Short-Term Reversal and 12-Month Momentum Carry the Largest Single-Characteristic ICs",
    labels={"IC": "Information Coefficient", "feature": "Characteristic"},
)
fig.update_layout(xaxis_tickangle=-45, height=500)
fig.add_hline(y=0, line_dash="dash", line_color="gray")
fig.show()

# %% [markdown]
# ---
#
# ## 5. 收益分布
#
# 目标变量 `ret` 表示下一月超额收益。与公司特征不同，收益**不做** rank normalization，
# 而是保留原始尺度，以便对预测结果进行经济解释。

# %%
# 按 split 统计收益分布。
return_stats = df.group_by("split").agg(
    pl.col("ret").mean().alias("mean"),
    pl.col("ret").std().alias("std"),
    pl.col("ret").min().alias("min"),
    pl.col("ret").max().alias("max"),
    pl.col("ret").quantile(0.25).alias("q25"),
    pl.col("ret").quantile(0.75).alias("q75"),
)
return_stats

# %%
# 收益分布
sample_size = min(100_000, len(df))
fig = px.histogram(
    df.sample(n=sample_size, seed=SEED).to_pandas(),  # 转换为 Plotly 兼容格式
    x="ret",
    color="split",
    nbins=100,
    title="Return Distributions Widen After 1990 as the Cross-Section Expands",
    labels={"ret": "Next-Month Return", "count": "Frequency"},
    opacity=0.7,
    barmode="overlay",
)
fig.show()

# %% [markdown]
# ---
#
# ## 6. 宏观指标（可选配套数据）
#
# Chen–Pelger–Zhu 论文将公司特征与 178 个宏观经济时间序列配对使用，包括 FRED-MD 的
# 124 个序列（McCracken and Ng，2016）、46 个公司特征的横截面中位数，以及 Welch and
# Goyal（2007）的 8 个 equity-premium predictor。SDF-GAN（第 14 章）等条件模型将其用作
# 状态变量。
#
# 随仓库提供的 academic Parquet 只包含公司特征和收益，宏观列单独提供。对该文件调用
# `include_macro=True` 不会产生任何变化。要为条件模型组装宏观面板，请按照原论文仓库
# <https://github.com/jasonzy121/Deep_Learning_Asset_Pricing> 的说明准备数据，并按
# `timestamp` 合并。

# %%
df_with_macro = load_firm_characteristics(split="all", include_macro=True)
macro_cols = [c for c in df_with_macro.columns if c.startswith("macro_")]
print(f"macro_* columns in shipped dataset: {len(macro_cols)}")

# %% [markdown]
# ---
#
# ## 第 7 节：局限与适用场景
#
# ### 该数据集适合用于
#
# 1. **机器学习模型基准测试**：比较线性模型、树模型和神经网络方法；
# 2. **超参数优化研究**：大样本支持充分的 HPO；
# 3. **可复现研究**：无需 WRDS 权限；
# 4. **教学**：使用干净、标准化的数据集进行学习。
#
# ### 该数据集不适合用于
#
# 1. **策略回测**：没有 asset ID，无法沿时间跟踪股票；
# 2. **组合构建**：不知道哪些收益属于同一只股票，无法形成组合；
# 3. **交易成本分析**：没有价格水平，只有归一化收益；
# 4. **基本面分析**：公司特征已经匿名化和归一化。
#
# ### 核心观点
#
# 该数据集可以回答：**“机器学习能否根据公司特征预测横截面收益差异？”**
#
# 它不能回答：**“这些预测在实践中能否转化为可交易收益？”**
#
# 实际交易策略参见本书的 ETF、Crypto 和 Futures 案例研究。

# %% [markdown]
# ## 核心要点
#
# 1. Chen–Pelger–Zhu 数据集为比较机器学习资产定价模型提供了干净的基准。
# 2. 横截面 rank normalization 将所有特征映射至 $[-0.5,+0.5]$，消除了尺度差异并
#    减弱异常值影响。
# 3. 单特征 IC 较小（$|\bar{\rho}| \le 0.04$），但在使用 Newey–West 方法校正月度 IC
#    序列的自相关后，部分特征仍然显著。领先信号 SUV、ST_REV、NI、BEME、r12_2 的
#    $|t_{\text{NW}}| > 5$。
# 4. 类别内部存在较强相关性，例如 BEME、Q、A2ME 之间的 $|\rho| > 0.8$；因此可考虑
#    正则化线性模型，以及能够原生处理共线性的树模型集成。
# 5. **局限**：没有 asset ID，因此该数据集适合预测准确率研究，不适合回测。
#
# **下一步**：参见 `case_studies/us_firm_characteristics/`，学习应用于该数据集的机器学习模型。

# %%
# 计算汇总统计量，用于量化结论
top_ic = ic_df.head(5)
bottom_ic = ic_df.sort("IC").head(5)
high_corr_count = len(high_corr_df)

print("=" * 70)
print("KEY INSIGHTS")
print("=" * 70)
print(f"""
Chen-Pelger-Zhu (2020) Academic Asset Pricing Dataset

## Dataset Structure
- Observations:  {len(df):,} stock-months
- Features:      46 firm characteristics (rank-normalized to [-0.5, +0.5])
- Returns:       Next-month excess returns (raw)
- Period:        1967-2016 (50 years)
- Splits:        Train (1967-1989), Valid (1990-1999), Test (2000-2016)

## Quantitative Findings

### Predictive Power (Information Coefficients)
Top 3 positive ICs: {", ".join([f"{r['feature']} (IC={r['IC']:.3f}, t_NW={r['t_stat_NW']:.1f})" for r in top_ic.head(3).iter_rows(named=True)])}
Top 3 negative ICs: {", ".join([f"{r['feature']} (IC={r['IC']:.3f}, t_NW={r['t_stat_NW']:.1f})" for r in bottom_ic.head(3).iter_rows(named=True)])}

### Correlation Structure
- Highly correlated pairs (|r| > 0.5): {high_corr_count}
- Valuation metrics form tight clusters (high collinearity)
- Momentum features relatively orthogonal to value/profitability

### Implications for ML Models
1. Lasso/Ridge may be needed to handle correlated features
2. Tree models naturally handle correlated features via splits
3. Neural networks benefit from the [-0.5, +0.5] normalization
4. The lack of asset IDs limits this to prediction accuracy studies only

## Usage
  from data import load_firm_characteristics
  train = load_firm_characteristics(split="train")
  X = train.drop(["timestamp", "ret"]).to_numpy()
  y = train["ret"].to_numpy()

## Reference
  Chen, Pelger, and Zhu (2020). "Deep Learning in Asset Pricing"
  https://github.com/jasonzy121/Deep_Learning_Asset_Pricing
""")
