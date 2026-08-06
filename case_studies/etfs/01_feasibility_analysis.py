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
# # ETF 案例研究：可行性分析
#
# 本 notebook 检验 ETF 数据集能否支持 `config/setup.yaml` 中声明的策略设计。
# `setup.yaml` 是经过人工维护的权威配置，涵盖投资范围、成本、决策频率、映射类别、
# 标签、参数扫描网格和评估协议。本 notebook 不改写该文件，而是为其中的取值提供证据：
# 投资范围宽度随时间的变化、point-in-time 可交易资格、多期限收益分布与交易成本的关系、
# walk-forward fold 示例，以及 edge-to-cost ratio。结论保存至
# `config/exploration/feasibility_report.json`。
#
# ## 学习目标
#
# - 验证数据是否满足 `setup.yaml` 对截面宽度、成本和 holdout 的假设
# - 实现投资范围内部的 point-in-time 可交易资格，避免在该层面引入存续偏差
# - 检验候选持有期限上的典型价格变动是否超过交易成本
# - 验证 walk-forward 结构中每个 fold 是否具备足够的截面宽度
# - 将结论保存为稳定产物，供后续 notebooks 直接引用
#
# ## 教材对应内容
#
# 第 6 章第 6.2–6.6 节
#
# ## 前置条件
#
# - 可通过 `load_etfs()` 获取 ETF 数据
# - 已存在 `config/setup.yaml`，作为策略规范的权威来源
# - 理解 walk-forward 交叉验证，参见第 6.5 节

# %%
"""ETF 案例研究：可行性分析。"""

import json
import warnings
from datetime import UTC, datetime

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import yaml

from data import load_etfs
from utils.paths import get_case_study_dir

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
START_DATE = "2006-01-01"
ADV_THRESHOLD = 10e6
MAX_SYMBOLS = 0

# %% [markdown]
# ## 配置

# %%
CASE_DIR = get_case_study_dir("etfs")
CASE_DIR.mkdir(parents=True, exist_ok=True)
EXPLORATION_DIR = CASE_DIR / "config" / "exploration"
EXPLORATION_DIR.mkdir(parents=True, exist_ok=True)

with open(CASE_DIR / "config" / "setup.yaml") as f:
    SETUP = yaml.safe_load(f)

STRATEGY_ID = SETUP["strategy_id"]
START_DATE = "2006-01-01"
END_DATE = "2025-12-31"
HOLDOUT_START = str(SETUP["evaluation"]["holdout_start"])


def as_float(value: object) -> float:
    """将 Polars 标量输出转为普通 float。"""
    return float(str(value))


# %% [markdown]
# ---
#
# ## A 部分：研究定位（第 6.2 节）
#
# ETF 能够以较高流动性和较低成本提供跨资产类别的分散敞口。本案例研究月度频率下的
# 价格类信号，在这一频率下，换手带来的成本通常仍处于可控范围。
#
# `setup.yaml` 声明交易设定。本 notebook 检查数据能否支持这些设定：
#
# - **投资范围**：整个样本期内，point-in-time 截面宽度是否充足？
# - **成本**：候选期限上的典型价格变动是否超过成本网格？
# - **评估**：walk-forward folds 是否具备足够的截面宽度？
# - **Holdout**：holdout 是否与训练数据彻底分离？

# %% [markdown]
# ---
#
# ## B 部分：投资范围与成本可行性（第 6.3–6.4 节）

# %% [markdown]
# ### B.1 加载并探索数据

# %%
etf_data = load_etfs()

start_dt = pl.Series([START_DATE]).str.to_date("%Y-%m-%d").item()
end_dt = pl.Series([END_DATE]).str.to_date("%Y-%m-%d").item()

prices = (
    etf_data.filter(pl.col("timestamp").is_between(start_dt, end_dt))
    .select(["symbol", "timestamp", "close", "volume"])
    .sort(["symbol", "timestamp"])
)

n_symbols = prices["symbol"].n_unique()
print(f"Loaded {n_symbols} ETFs, {len(prices):,} rows")
print(f"Period: {prices['timestamp'].min()} to {prices['timestamp'].max()}")

# %% [markdown]
# **说明**：`load_etfs()` 返回的 `close` 列已对拆股和分红进行复权。
# 这里通过核对 SPY 在 2006 年的价格水平加以验证。

# %%
spy_2006 = prices.filter((pl.col("symbol") == "SPY") & (pl.col("timestamp").dt.year() == 2006))
spy_first_close = as_float(spy_2006["close"].first())
assert spy_first_close < 130, (
    f"SPY 2006 close={spy_first_close:.2f} looks unadjusted (expected ~$90-100 adjusted)"
)
print(f"SPY 2006 first close: ${spy_first_close:.2f} (adjusted -- verified)")

# %% [markdown]
# ### B.2 投资范围筛选：滚动 Point-in-Time 方法
#
# 回测中一个严重错误是使用**样本末期信息**筛选投资范围。例如，以当前成交量筛选
# “ADV > 5,000 万美元的 ETF”，会排除历史上流动性充足、但后来成交量下降的 ETF。
#
# 正确方法是**滚动筛选**：每个决策时点只使用当时已经可获得的信息。
#
# 本案例依次完成：
# 1. 探索美元成交额的历史分布
# 2. 设定现实但相对宽松的阈值，本例用于教学而非生产
# 3. 实现 point-in-time 投资范围成员资格

# %% [markdown]
# #### 探索性分析：美元成交额的时间分布
#
# 设定阈值之前，需要先了解美元成交额如何随时间变化。当前看似合理的阈值，
# 在 2007 年可能会排除大多数 ETF。

# %%
# 计算日度美元成交额。
prices_with_dv = prices.with_columns((pl.col("close") * pl.col("volume")).alias("dollar_volume"))

# 年度统计：计算每年全部“ETF—交易日”样本的美元成交额分布。
annual_dv_stats = (
    prices_with_dv.with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(
        pl.col("dollar_volume").median().alias("median_dv"),
        pl.col("dollar_volume").quantile(0.25).alias("p25_dv"),
        pl.col("dollar_volume").quantile(0.75).alias("p75_dv"),
        pl.col("dollar_volume").quantile(0.90).alias("p90_dv"),
        pl.col("symbol").n_unique().alias("n_etfs"),
    )
    .sort("year")
)

# 以 DataFrame 展示，数值单位为百万美元。
annual_dv_stats.select(
    [
        "year",
        (pl.col("median_dv") / 1e6).round(1).alias("median_$M"),
        (pl.col("p75_dv") / 1e6).round(1).alias("p75_$M"),
        (pl.col("p90_dv") / 1e6).round(1).alias("p90_$M"),
        "n_etfs",
    ]
)

# %% [markdown]
# #### 美元成交额变化可视化

# %%
fig, ax = plt.subplots(figsize=(10, 4))

years = annual_dv_stats["year"].to_numpy()
median_dv = annual_dv_stats["median_dv"].to_numpy() / 1e6
p75_dv = annual_dv_stats["p75_dv"].to_numpy() / 1e6
p90_dv = annual_dv_stats["p90_dv"].to_numpy() / 1e6

ax.fill_between(years, median_dv, p75_dv, alpha=0.3, color="#606060", label="p50-p75")
ax.fill_between(years, p75_dv, p90_dv, alpha=0.2, color="#808080", label="p75-p90")
ax.plot(years, median_dv, "o-", color="#404040", linewidth=2, label="Median")
ax.plot(years, p90_dv, "s--", color="#606060", linewidth=1, label="90th percentile")

# 标出候选阈值。
ax.axhline(10, color="black", linestyle=":", linewidth=1.5, label="$10M threshold")
ax.axhline(50, color="#404040", linestyle=":", linewidth=1.5, label="$50M threshold")

ax.set_xlabel("Year")
ax.set_ylabel("Dollar Volume ($ millions/day)")
ax.set_title("ETF Dollar Volume Distribution Over Time")
ax.legend(loc="upper left")
ax.set_ylim(0, None)
sns.despine()

fig.tight_layout()
plt.show()

# %% [markdown]
# #### 结果解读
#
# 图中可以看到：
# - 随着市场增长和 ETF 普及，美元成交额明显上升
# - 日均 5,000 万美元的阈值会排除早期年份的许多 ETF
# - 从历史样本看，日均 1,000 万美元的阈值覆盖面更广
#
# **在本教学案例中**，采用较宽松的 1,000 万美元阈值，以维持足够宽的投资范围；
# 这 100 只 ETF 本身已经按流动性筛选。生产系统可以使用更高阈值，但必须考虑市场结构
# 随时间变化的问题。

# %% [markdown]
# #### 实现滚动投资范围筛选
#
# 符合 point-in-time 原则的处理是：每年年末计算历史 ADV，并据此筛选下一年度可交易 ETF。

# %%
# 对每只 ETF，在各月末计算过去 252 个交易日的 ADV，
# 再应用阈值生成 point-in-time 投资范围成员资格。

# 教学示例采用简化处理：计算年度 ADV，并将结果用于下一年度。
# 注意，年度粒度比月度决策频率更粗。如果某只 ETF 在 3 月失去流动性，
# 按该规则仍会在当年 12 月前保持“可交易”。生产系统应在每个决策日使用历史窗口
# 重新计算资格，例如采用 63 日或 126 日滚动 ADV。
annual_adv = (
    prices_with_dv.with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by(["symbol", "year"])
    .agg(
        pl.col("dollar_volume").mean().alias("avg_dv"),
        pl.col("timestamp").count().alias("n_days"),
    )
    .filter(pl.col("n_days") >= 200)  # 要求该年度大部分交易日都有数据。
    .sort(["symbol", "year"])
)

# 阈值：日均 1,000 万美元，本教学案例采用相对宽松的设定。
ADV_THRESHOLD = 10e6

eligible_by_year = (
    annual_adv.filter(pl.col("avg_dv") >= ADV_THRESHOLD)
    .with_columns((pl.col("year") + 1).alias("eligible_year"))
    .select(["symbol", "eligible_year", "avg_dv"])
)

# 统计每年具备资格的 ETF 数量。
eligibility_counts = (
    eligible_by_year.group_by("eligible_year")
    .agg(pl.col("symbol").n_unique().alias("n_eligible"))
    .sort("eligible_year")
)

print(f"Eligible ETFs per year (ADV threshold: ${ADV_THRESHOLD / 1e6:.0f}M):")
eligibility_counts

# %% [markdown]
# #### Point-in-Time 投资范围：资格掩码
#
# **关键要求**：不能根据完整样本期资格筛选出固定资产列表，否则会使用未来信息并引入
# 存续偏差。这里创建 point-in-time 资格表，供后续代码在每个决策日使用。
#
# 规则是：只有在 Y-1 年达到 ADV 阈值的 ETF，才可在 Y 年交易。
#
# **两层偏差评估**：
#
# 理解本案例的存续偏差，需要区分两个层次：
#
# - **第一层（投资范围构成）**：这 100 只 ETF 是事后根据样本末期（2025 年）的相关性
#   和流动性选出的。2007 年流动性充足、但后来退市或被合并的 ETF 不在样本内。
#   如果没有难以取得的历史成分数据，这一偏差**无法彻底解决**。由于负面结果被排除，
#   表观信号质量可能被高估。
#
# - **第二层（投资范围内部资格）**：在既定的 100 只 ETF 样本内，point-in-time ADV
#   筛选能够正确阻止未来流动性信息进入决策。ETF 只有在 Y-1 年达到阈值后，才可在
#   Y 年交易。这一层处理**符合** point-in-time 原则。
#
# 两层处理存在一定张力：滚动筛选保证了第二层的严谨性，但第一层已经包含它试图避免的
# 偏差。需要明确，得到缓解的是投资范围内部的资格偏差，尚未解决的是投资范围构成本身
# 的存续偏差。
#
# 1,000 万美元 ADV 阈值也没有进行通胀调整。2006 年与 2025 年的 1,000 万美元购买力
# 并不相同。更严谨的做法是降低早期年份阈值，例如按 CPI 或总市值增长比例缩放。
# 为保持示例简洁，这里使用固定阈值；这 100 只 ETF 已经做过流动性初筛。

# %%
# 数据集中的全部资产均作为候选标的。
ASSETS = prices["symbol"].unique().sort().to_list()

# 资格表记录每项资产可在哪些年份交易；
# `eligibility_by_year` 已包含 `(asset, eligible_year)` 对。
eligibility_table = eligible_by_year.select(["symbol", "eligible_year"]).unique()

# 汇总每年具备资格的 ETF 数量。
eligibility_summary = (
    eligibility_table.group_by("eligible_year")
    .agg(pl.col("symbol").count().alias("n_eligible"))
    .sort("eligible_year")
)

print(f"\nCandidate universe: {len(ASSETS)} ETFs (all assets in dataset)")
print("Point-in-time eligibility determined annually based on prior-year ADV")
print("\nEligible ETFs by year:")
eligibility_summary

# %% [markdown]
# ---
#
# ### B.3 交易成本分析：持有期限可行性
#
# 任何交易策略都需要回答一个基本问题：**在哪些持有期限上，典型价格变动能够超过
# 交易成本？**
#
# 该分析用于筛选值得研究的期限，但不预设具体信号类型。

# %% [markdown]
# #### 多期限收益率分布
#
# 分别计算日频、周频和月频收益率，并将其分布与交易成本比较。

# %%
# 筛选投资范围内的资产。
universe_prices = prices.filter(pl.col("symbol").is_in(ASSETS)).sort(["symbol", "timestamp"])

# 日收益率。
daily_returns = (
    universe_prices.with_columns(
        (pl.col("close") / pl.col("close").shift(1) - 1).over("symbol").alias("return")
    )
    .filter(pl.col("return").is_not_null())
    .select(["symbol", "timestamp", "return"])
)

# 周收益率，重采样至周末。
weekly_prices = (
    universe_prices.with_columns(pl.col("timestamp").dt.strftime("%G-W%V").alias("week"))
    .group_by(["symbol", "week"])
    .agg(pl.col("close").last().alias("close"), pl.col("timestamp").max().alias("timestamp"))
    .sort(["symbol", "timestamp"])
)
weekly_returns = weekly_prices.with_columns(
    (pl.col("close") / pl.col("close").shift(1) - 1).over("symbol").alias("return")
).filter(pl.col("return").is_not_null())

# 月收益率。
monthly_prices = (
    universe_prices.with_columns(pl.col("timestamp").dt.strftime("%Y-%m").alias("month"))
    .group_by(["symbol", "month"])
    .agg(pl.col("close").last().alias("close"), pl.col("timestamp").max().alias("timestamp"))
    .sort(["symbol", "timestamp"])
)
monthly_returns = monthly_prices.with_columns(
    (pl.col("close") / pl.col("close").shift(1) - 1).over("symbol").alias("return")
).filter(pl.col("return").is_not_null())

print(f"Daily returns: {len(daily_returns):,} observations")
print(f"Weekly returns: {len(weekly_returns):,} observations")
print(f"Monthly returns: {len(monthly_returns):,} observations")

# %% [markdown]
# #### 各期限汇总统计
#
# 核心问题是：绝对价格变动中，有多大比例超过双边交易成本？

# %%
# 提取绝对收益率。
daily_abs = daily_returns["return"].abs().to_numpy()
weekly_abs = weekly_returns["return"].abs().to_numpy()
monthly_abs = monthly_returns["return"].abs().to_numpy()

# 成本假设：单边 10 bps，双边合计 20 bps。
PER_LEG_COST_BPS = 10
ROUND_TRIP_COST_BPS = 2 * PER_LEG_COST_BPS
ROUND_TRIP_COST = ROUND_TRIP_COST_BPS / 10_000  # 0.0020


# 构建汇总 DataFrame。
def compute_return_stats(data: np.ndarray, horizon: str) -> dict:
    """计算指定期限的收益率分布统计量。"""
    return {
        "horizon": horizon,
        "median_pct": np.median(data) * 100,
        "mean_pct": np.mean(data) * 100,
        "std_pct": np.std(data) * 100,
        "p75_pct": np.percentile(data, 75) * 100,
        "p95_pct": np.percentile(data, 95) * 100,
        "pct_above_20bps": (data > ROUND_TRIP_COST).mean() * 100,
    }


return_stats = pl.DataFrame(
    [
        compute_return_stats(daily_abs, "Daily"),
        compute_return_stats(weekly_abs, "Weekly"),
        compute_return_stats(monthly_abs, "Monthly"),
    ]
)

# %% [markdown]
# **收益率分布汇总**（绝对收益率）：

# %%
return_stats.select(
    [
        "horizon",
        pl.col("median_pct").round(2).alias("median %"),
        pl.col("mean_pct").round(2).alias("mean %"),
        pl.col("std_pct").round(2).alias("std %"),
        pl.col("p75_pct").round(2).alias("p75 %"),
        pl.col("p95_pct").round(2).alias("p95 %"),
    ]
)

# %% [markdown]
# **超过成本阈值的价格变动比例**（双边成本 = 20 bps）：

# %%
# 成本阈值分析。
COST_THRESHOLDS_BPS = [10, 20, 30, 50]

cost_exceedance = []
for horizon, data in [("Daily", daily_abs), ("Weekly", weekly_abs), ("Monthly", monthly_abs)]:
    row = {"horizon": horizon}
    for cost_bps in COST_THRESHOLDS_BPS:
        row[f"{cost_bps}_bps"] = (data > cost_bps / 10_000).mean() * 100
    cost_exceedance.append(row)

cost_df = pl.DataFrame(cost_exceedance)
cost_df.select(
    [
        "horizon",
        pl.col("10_bps").round(1).alias("10 bps %"),
        pl.col("20_bps").round(1).alias("20 bps %"),
        pl.col("30_bps").round(1).alias("30 bps %"),
        pl.col("50_bps").round(1).alias("50 bps %"),
    ]
)

# %% [markdown]
# #### 收益率分布可视化
#
# 图中展示各期限的收益率分布，并标出成本参考线。持有期限越长，分布越宽。

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# 使用灰度配色，便于教材印刷。
horizons = [
    ("Daily", daily_abs, "#404040"),
    ("Weekly", weekly_abs, "#707070"),
    ("Monthly", monthly_abs, "#a0a0a0"),
]

for ax, (label, data, color) in zip(axes, horizons, strict=False):
    # 为各期限使用不同的 x 轴范围，以显示实际分布形态。
    if label == "Daily":
        xlim = 0.06
    elif label == "Weekly":
        xlim = 0.10
    else:
        xlim = 0.15

    # 直方图。
    bins = np.linspace(0, xlim, 40)
    ax.hist(data[data < xlim], bins=bins, density=True, alpha=0.7, color=color, edgecolor="white")

    # 成本参考线。
    ax.axvline(ROUND_TRIP_COST, color="black", linestyle="--", linewidth=2, label="Cost: 20 bps")

    # 统计量标注。
    median_val = np.median(data)
    frac_above = (data > ROUND_TRIP_COST).mean()
    ax.axvline(median_val, color="#404040", linestyle="-", linewidth=1.5, alpha=0.7)

    stats_text = f"Median: {median_val * 100:.2f}%\n{frac_above:.0%} > cost"
    ax.text(
        0.95,
        0.95,
        stats_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )

    ax.set_xlabel("Absolute Return")
    ax.set_title(f"{label} Horizon")
    ax.set_xlim(0, xlim)
    ax.legend(loc="upper right", fontsize=9)

axes[0].set_ylabel("Density")
fig.suptitle("ETF Return Distributions by Horizon", fontsize=12, fontweight="bold")
sns.despine()
fig.tight_layout()
plt.show()

# %% [markdown]
# #### 结果解读
#
# 各期限的收益率分布明显不同。结合上表：
#
# - **日频**：中位数价格变动相对于成本较小。虽然多数变动超过 20 bps，
#   但高换手策略的成本余量仍然有限。
# - **周频**：价格变动更大，相对于成本具有合理余量。
# - **月频**：绝大多数样本中的价格变动都明显超过成本。
#
# **将分析连接到成本模型**：上表覆盖 10–50 bps 的双边成本。设定的成本模型为单边
# 5–15 bps，即双边 10–30 bps，分别对应表中的 10、20 和 30 bps 列。对于 SPY、QQQ
# 等大型高流动性 ETF，在较低的 10 bps 双边成本下，即使日度变动也约有 75% 超过成本。
# 对于成本较高的中小型主题 ETF，在 30 bps 双边成本下，通常只有月度变动具备充足余量。
# 因此，期限选择不仅取决于期限本身，还取决于所交易 ETF 的*成本层级*。
#
# **本分析提供筛选依据，但不直接决定策略**：三个期限都具备研究可行性。
# 第 7 章将分别检验各期限上的特征表现。

# %% [markdown]
# #### 成本设定：按股佣金 + 分层价差
#
# `setup.yaml::costs.model = per_share_plus_spread`：成本由按股佣金和各资产以
# 美元/股计的半价差组成，而不是统一的 bps 费率。
#
# **佣金。** `per_share = 0.0035` 对应 IBKR Pro Tiered 的最高费率档，接近零售规模
# 执行月度 ETF 轮动时可见的券商费率。`ml4t-backtest` 将其设为库默认值，来源是已取得的
# IBKR Pro 定价资料，不需要由成本分派器自行估计。
#
# **价差。** `setup.yaml::costs.asset_spreads` 中的逐资产半价差映射，根据行业经验
# 为各 ticker 分层：大型 ETF（SPY/QQQ/IWM/EFA/EEM/DIA/VTI/VOO）为 0.5 美分，
# XL* 行业基金为 1 美分，主题、区域和因子 ETF 默认为 2 美分。这是一项*有依据的简化*：
# ETF 名义价格在验证期内变化不大，因此静态映射尚可接受，但它**不是实证测量值**。
# 当前没有覆盖广泛 ETF 投资范围、达到 AlgoSeek 质量的 NBBO 报价。可对照的
# `nasdaq100_microstructure` 案例拥有 100 只 NASDAQ-100 股票的 AlgoSeek 分钟线
# NBBO 收盘报价，但这些测量不能作为高流动性 ETF 价差的代理，因为证券和微观结构
# 均不相同。因此，分层 ETF 映射应理解为熟悉美国 ETF 的机构交易员对常见费率的
# 专业判断，而非基于报价的估计。`16_costs.py` 会在 bps 与按股成本网格上进行敏感性
# 扫描，检验该假设的稳健性。

# %% [markdown]
# ### B.4 可行性比率
#
# 在继续研究前，先用简单的 edge-to-cost ratio 检查典型信号幅度是否明显超过交易成本。

# %%
median_monthly_abs_return = float(np.median(monthly_abs))
feasibility_ratio = median_monthly_abs_return / ROUND_TRIP_COST
print(
    f"Median monthly |return|: {median_monthly_abs_return:.4f} ({median_monthly_abs_return * 10000:.1f} bps)"
)
print(f"Round-trip cost: {ROUND_TRIP_COST:.4f} ({ROUND_TRIP_COST * 10000:.0f} bps)")
print(f"Edge-to-cost ratio: {feasibility_ratio:.1f}x")
print(f"Assessment: {'PROCEED' if feasibility_ratio > 1.0 else 'KILL -- edge too thin'}")

# %% [markdown]
# ---
#
# ## C 部分：设计决策
#
# 设计决策指 `setup.yaml` 中记录的策略选择，上述可行性证据为这些选择提供支持。
# 决策依据写在这里，而不是写进 YAML 配置。

# %% [markdown]
# ### C.1 决策频率
#
# 月末月频是跨资产动量研究的常见频率（Moskowitz、Ooi 与 Pedersen，2012；
# Asness、Moskowitz 与 Pedersen，2013），便于将结果与已发表基准直接比较。
# 但这一选择仍需检验，不能只因文献惯例而接受。
#
# **周频（5 日）决策**可将有效样本量扩大约 4 倍，约为 1,040 个周度决策日，
# 对比约 240 个月度决策日，从而提高每个 fold 的 IC 估计稳定性。purging 的样本损耗
# 也更低：一周 purge 只损失 5 个交易日，而月频需要 21 日。上方成本分析表明，
# 对大多数标的而言，周度绝对收益率能够较充分地超过 20 bps 双边成本阈值。
#
# 但周频也会带来实际问题：换手率会机械性上升；即使信号变化缓慢，周度再平衡也会放大
# 噪声驱动的排序变化。信号期限与决策频率的匹配同样需要谨慎。可以按周评估信号、
# 仍使用 4 周前瞻标签，但标签窗口重叠后必须正确设置 purge/embargo。
#
# 因此，决策频率被视为**一级参数**。`setup.yaml` 将月末月频声明为默认值
# （`decision.cadence: monthly_month_end`），同时提供 `fwd_ret_5d` 作为周度期限标签，
# 用于对照分析。

# %% [markdown]
# ### C.2 终止条件
#
# 终止条件是可证伪的检查点。触发任一条件，都应放弃策略或进行实质性重构。
# 预先定义这些条件可以防止事后合理化。以下阈值依据上方的成本超越比例和
# edge-to-cost 分析设定：
#
# - **KC1（IC 下限）**：全部 3–12 个月回看期限的 IC < 0.01 且 t 统计量 < 2.0。
#   在第 8 章特征评估中检验。
# - **KC2（收益边际—成本）**：计入现实交易成本后，edge-to-cost ratio < 1.0。
#   在第 7 章标签评估或第 17 章回测中检验。上方 B.4 在模型训练前，已使用原始收益
#   幅度预检该条件。
# - **KC3（弱于等权基准）**：全部测试 folds 中，等权基准同时取得更高 Sharpe 和
#   更低最大回撤。在第 17 章回测中检验。

# %% [markdown]
# ### C.3 映射类别
#
# `setup.yaml` 声明最简单且可信的映射：**只做多、等权、top-N**
# （`mapping.class: long_only_rank_and_rebalance`，`sizing: equal_weight`）。
# 只做多较为合适，原因有三：多数 ETF 做空困难或成本较高；本案例面向只做多的组合构建；
# 只做多能把排序信号与空头侧复杂性分离。等权是附加假设最少的仓位规则，可以避免引入
# risk parity、inverse volatility 等二次优化，干扰对排序信号本身的评估。第 18 章将通过
# `setup.yaml` 中的 `backtest.sweep.allocators` 网格研究其他权重方案。

# %% [markdown]
# ---
#
# ## D 部分：Walk-Forward 结构（第 6.5 节）
#
# 验证数据是否支持 `setup.yaml::evaluation` 中声明的 walk-forward 设计，包括
# `n_splits`、`train_size`、`val_size` 和 `holdout_start`。

# %% [markdown]
# ### D.1 有效样本量与数据覆盖范围

# %%
n_decision_dates = monthly_prices["month"].n_unique()
first_month = monthly_prices["month"].min()
last_month = monthly_prices["month"].max()
n_years = n_decision_dates / 12

print("Data Coverage:")
print(f"  Period: {first_month} to {last_month}")
print(f"  Decision points (months): {n_decision_dates}")
print(f"  Approx years: {n_years:.1f}")

# %% [markdown]
# ### D.2 Walk-Forward Fold 示例
#
# 实际数据划分由 `case_studies/utils/cv_window.py` 负责。本单元根据权威配置
# `setup.yaml` 的参数复现 fold 边界，以验证数据能够支持声明的设计。每个 fold 包含：
#
# - **训练期**：`setup.yaml::evaluation.train_size`
# - **测试期**：`setup.yaml::evaluation.val_size`
# - **Purge gap**：训练期结束与测试期开始之间间隔 1 个月，与月度主要标签的
#   21 日 buffer 对应

# %%
n_splits_declared = int(SETUP["evaluation"]["n_splits"])
purge_months = 1  # 与月频下 setup.yaml::labels.buffer 的 21 日设定对应。
train_months = 10 * 12  # setup.yaml::evaluation.train_size = 10Y。
test_months = 1 * 12  # setup.yaml::evaluation.val_size = 1Y。
step_months = 1 * 12  # 连续且互不重叠。

# 获取排序后的月末决策日列表。
decision_dates = (
    monthly_prices.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()
)

# Holdout 边界。
holdout_start_dt = pl.Series([HOLDOUT_START]).str.to_date("%Y-%m-%d").item()
cv_dates = [d for d in decision_dates if d < holdout_start_dt]

# 生成数据划分。
splits = []
test_start_idx = train_months

while test_start_idx + test_months <= len(cv_dates):
    train_start_idx = test_start_idx - train_months
    train_end_idx = test_start_idx - purge_months  # purge gap。
    test_end_idx = test_start_idx + test_months

    split = {
        "fold": len(splits) + 1,
        "train_start": cv_dates[train_start_idx].strftime("%Y-%m-%d"),
        "train_end": cv_dates[train_end_idx - 1].strftime("%Y-%m-%d"),
        "test_start": cv_dates[test_start_idx].strftime("%Y-%m-%d"),
        "test_end": cv_dates[test_end_idx - 1].strftime("%Y-%m-%d"),
        "purge_months": purge_months,
    }
    splits.append(split)
    test_start_idx += step_months

print(f"Generated {len(splits)} walk-forward folds")

# 合理性检查：确认全部 folds 都位于 holdout 之前的数据范围内。
assert len(splits) == n_splits_declared, (
    f"Expected {n_splits_declared} folds (setup.yaml), got {len(splits)}"
)
last_test_end = splits[-1]["test_end"]
print(f"Last fold test end: {last_test_end}  |  Holdout start: {HOLDOUT_START}")
assert last_test_end < HOLDOUT_START, (
    f"Last fold ({last_test_end}) overlaps holdout ({HOLDOUT_START})"
)

# %% [markdown]
# **Walk-forward fold 汇总：**

# %%
splits_df = pl.DataFrame(splits)
splits_df

# %% [markdown]
# #### 各 Fold 的投资范围宽度
#
# 统计各测试期具备资格的 ETF 数量，验证每个 fold 是否有足够的截面宽度。
# 如果早期 folds 过窄，截面信号会被削弱，因为五分位数排序需要合理的样本数量。

# %%
fold_breadth = []
for split in splits:
    test_year = int(split["test_start"][:4])
    n_eligible = eligibility_table.filter(pl.col("eligible_year") == test_year).height
    fold_breadth.append(
        {
            "fold": split["fold"],
            "test_year": test_year,
            "n_eligible": n_eligible,
        }
    )

fold_breadth_df = pl.DataFrame(fold_breadth)
print("Eligible ETFs per fold test period:")
fold_breadth_df

# %% [markdown]
# 所有 folds 都有 70 只以上具备资格的 ETF，足以进行截面排序和五分位数组合构建。
# 早期 folds 的 ETF 较少，是因为 ARKK、XLC 等标的当时尚未上市；这是符合
# point-in-time 原则的正确结果，并非数据问题。

# %% [markdown]
# ---
#
# ## E 部分：资格数据产物
#
# Point-in-time 的“资产—年份”资格表，是本 notebook 生成的唯一决策相关产物；
# 其余设定均保存在 `setup.yaml`。由于 ADV 筛选按年执行，资格表以年份为键。
# 后续标签和特征使用该表执行 point-in-time 成员筛选。

# %%
eligibility_path = CASE_DIR / "eligibility.csv"
eligibility_table.select(["symbol", "eligible_year"]).sort(["symbol", "eligible_year"]).write_csv(
    eligibility_path
)
print(f"Written: {eligibility_path} ({len(eligibility_table):,} asset-year pairs)")

# %% [markdown]
# ---
#
# ## F 部分：研究发现与 `setup.yaml` 对照
#
# 权威策略声明位于 `config/setup.yaml`。本节逐项列出配置参数及其对应的可行性证据。
# 这里不会重新生成 `setup.yaml`；该文件是人工维护的权威来源，本 notebook 只读取它。

# %%
# 对照报告中使用的统计量。
median_d_abs_pct = float(np.median(daily_abs) * 100)
median_w_abs_pct = float(np.median(weekly_abs) * 100)
median_m_abs_pct = float(np.median(monthly_abs) * 100)
frac_d_above_20 = float((daily_abs > 0.0020).mean())
frac_w_above_20 = float((weekly_abs > 0.0020).mean())
frac_m_above_20 = float((monthly_abs > 0.0020).mean())
n_eligible_min = int(min(fb["n_eligible"] for fb in fold_breadth))
n_eligible_max = int(max(fb["n_eligible"] for fb in fold_breadth))
n_folds_generated = int(len(splits))

print("=" * 78)
print("Setup.yaml knobs vs feasibility evidence")
print("=" * 78)

print()
print(f"universe.n_assets = {SETUP['universe']['n_assets']}")
print(f"  -> point-in-time eligible per fold: min={n_eligible_min}, max={n_eligible_max}")
print("  -> sufficient for cross-sectional ranking (>=70 per fold)")

print()
print(f"decision.cadence = {SETUP['decision']['cadence']}")
print(
    f"  -> median |monthly return| = {median_m_abs_pct:.2f}%; "
    f"{frac_m_above_20 * 100:.0f}% exceed 20bps RT"
)

print()
print(f"costs.model = {SETUP['costs']['model']}")
print(f"  -> at 20bps RT: edge-to-cost = {feasibility_ratio:.0f}x at monthly horizon")
print(f"  -> daily moves > 20bps: {frac_d_above_20 * 100:.0f}%")
print(f"  -> weekly moves > 20bps: {frac_w_above_20 * 100:.0f}%")

print()
print(f"labels.primary = {SETUP['labels']['primary']}")
print(
    f"  -> median |21d return| = {median_m_abs_pct:.2f}% = "
    f"{(median_m_abs_pct / 100) / 0.002:.0f}x a 20bps cost"
)

print()
print(f"labels.variants = {SETUP['labels']['variants']}")
print(
    f"  -> median |weekly return| = {median_w_abs_pct:.2f}% ({frac_w_above_20 * 100:.0f}% > 20bps)"
)

print()
print(f"evaluation.n_splits = {SETUP['evaluation']['n_splits']}")
print(f"  -> generated {n_folds_generated} folds; declared count matches")
print(
    f"  -> holdout {SETUP['evaluation']['holdout_start']} "
    f"to {SETUP['evaluation']['holdout_end']}; "
    f"last test ends {splits[-1]['test_end']}"
)

# %% [markdown]
# ### 保存可行性结论

# %%
feasibility_report = {
    "case_study_id": "etfs",
    "computed_at_utc": datetime.now(UTC).isoformat(),
    "data_period": {"start": START_DATE, "end": END_DATE},
    "universe": {
        "n_assets_declared": int(SETUP["universe"]["n_assets"]),
        "n_eligible_per_fold_min": n_eligible_min,
        "n_eligible_per_fold_max": n_eligible_max,
    },
    "return_distribution_abs_pct": {
        "daily_median": median_d_abs_pct,
        "weekly_median": median_w_abs_pct,
        "monthly_median": median_m_abs_pct,
    },
    "cost_exceedance_at_20bps_pct": {
        "daily": frac_d_above_20 * 100,
        "weekly": frac_w_above_20 * 100,
        "monthly": frac_m_above_20 * 100,
    },
    "feasibility_ratio_monthly_at_20bps": float(feasibility_ratio),
    "walk_forward": {
        "n_folds_generated": n_folds_generated,
        "n_splits_declared": int(SETUP["evaluation"]["n_splits"]),
        "holdout_start": HOLDOUT_START,
        "last_test_end": splits[-1]["test_end"],
    },
}

report_path = EXPLORATION_DIR / "feasibility_report.json"
with open(report_path, "w") as f:
    json.dump(feasibility_report, f, indent=2)
print(f"Written: {report_path}")

# %% [markdown]
# ---
#
# ## 主要结论
#
# 1. **投资范围**：偏差需要分两层看。投资范围构成本身存在存续偏差，且无法完全解决，
#    因为 100 只 ETF 是事后筛选的；投资范围内部资格则符合 point-in-time 原则，
#    使用 1,000 万美元 ADV 年度阈值并滞后一年。每个 fold 至少有 70 只合格 ETF。
# 2. **成本可行性**：三个期限都超过 20 bps 双边成本阈值，但余量取决于成本层级。
#    大型高流动性 ETF 在 10 bps 双边成本下可以支持日频策略；成本为 30 bps 的小型
#    主题 ETF 则需要月度持有期。`setup.yaml` 通过分层 `costs.asset_spreads` 兼容两者。
# 3. **决策频率**：为便于与文献比较，默认使用月末月频；同时通过
#    `labels.variants: [fwd_ret_5d]` 检验周频对照方案。
# 4. **映射**：只做多、等权、top-N 是最简单且可信的基线；其他配置由
#    `setup.yaml::backtest.sweep.allocators` 扫描，并在第 17–18 章研究。
# 5. **评估**：设置 8 个 walk-forward folds，并确认 holdout 与训练期分离，
#    由 `evaluation.holdout_start` 强制执行。
# 6. **终止条件**：KC2（edge-to-cost > 1.0）已经通过。按原始收益幅度计算，
#    月度期限的可行性比率明显高于 1。KC1（IC 下限）与 KC3（弱于等权基准）
#    留待后续章节检验。
#
# **已知局限**：
# - 第一层存续偏差已经披露，但尚未解决。
# - 年度资格筛选的粒度粗于月度决策频率。
# - 1,000 万美元 ADV 阈值未进行通胀调整。
#
# **写出的研究产物**：
# - `eligibility.csv`：point-in-time 的“资产—年份”成员资格。
# - `config/exploration/feasibility_report.json`：汇总统计，后续 notebooks 和章节
#   README 无需重新运行本 notebook 即可引用。
#
# **下一步**：第 7 章将按照 `setup.yaml::labels` 声明的月度与周度期限创建标签。
