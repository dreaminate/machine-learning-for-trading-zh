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
# # 另类数据评估：DeFi TVL 案例
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：另类数据尽职调查见 4.4 节
#
# ## 研究目的
#
# 本 Notebook 使用**真实数据**，即 DeFi Llama 的总锁仓价值（Total Value Locked，TVL）
# 指标，展示严格的另类数据评估框架。分析不止停留在理论检查清单，而是实际计算信号质量、
# 检查数据缺口，并判断该免费数据集是否值得接入交易研究流程。
#
# ## 学习目标
#
# 完成本 Notebook 后，你应能够：
# - 将四维评估框架应用于真实另类数据；
# - 计算信息系数（Information Coefficient，IC）并实证分析信号衰减；
# - 从覆盖率、缺口、方法透明度等维度评估数据质量；
# - 评估区块链数据的法律与合规问题；
# - 根据数据成本计算盈亏平衡所需的 alpha。
#
# ## 评估框架
#
# 本 Notebook 设置四道门槛：**信号、数据、法律与商业**。教材正文将其展开为七项检查：
# 独特性、衰减、质量、覆盖率、延迟、法律，以及工程与经济性。目标是避免虚假的精确性：
# 时点数据（PIT）或法律合规等硬性门槛只要有一项不通过，无论综合得分多高，都应阻止
# 数据接入。
#
# | 门槛 | 核心问题 |
# |------|----------|
# | **信号** | 能否预测收益率？信号衰减有多快？ |
# | **数据** | 覆盖率、缺口和方法如何？是否具备时点数据？ |
# | **法律** | 数据来源是否合法？是否存在重大非公开信息（MNPI）风险或使用限制？ |
# | **商业** | 成本与价值是否匹配？应自行构建还是采购？API 是否可靠？ |
#
# ## 前后关联
#
# - **数据源**：[`09_onchain_fundamentals`](09_onchain_fundamentals.ipynb) 加载 TVL 数据；
# - **框架**：该评估方法适用于任意另类数据集；
# - **下游**：根据评估结果决定是否接入第 8 章特征体系。

# %%
"""使用真实 DeFi TVL 数据源评估另类数据的四个维度。"""

import warnings

warnings.filterwarnings("ignore")

from dataclasses import dataclass

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_coingecko_ohlcv, load_defillama_chain_tvl
from utils.style import COLORS

print("Alternative Data Evaluation: DeFi TVL Case Study")


# %% tags=["parameters"]
# 默认配置；CI 中由 Papermill 注入覆盖参数

# %% [markdown]
# ---
#
# ## 第 1 节：加载数据
#
# 评估 DeFi TVL 能否预测 ETH 收益率。两组数据均来自统一的链上数据下载器；执行一次后
# 即可离线工作：
#
# ```bash
# python data/crypto/onchain/download.py
# ```
#
# 若预期 Parquet 文件缺失，加载器会抛出 `DataNotFoundError` 并给出准确命令，不会隐式
# 访问网络。

# %%
tvl_data = load_defillama_chain_tvl("total").with_columns((pl.col("tvl_usd") / 1e9).alias("tvl_bn"))

# CoinGecko 在下载日返回两行：日内汇总与日度汇总。这里取最后一条观测，将每个日期压缩为
# 一行；否则下方内连接会把重复记录传播到全部下游特征。
eth_data = (
    load_coingecko_ohlcv("ethereum")
    .select(pl.col("timestamp"), pl.col("price_usd").alias("eth_price"))
    .group_by("timestamp")
    .agg(pl.col("eth_price").last())
    .sort("timestamp")
)

print(
    f"TVL observations: {len(tvl_data):,} ({tvl_data['timestamp'].min()} → {tvl_data['timestamp'].max()})"
)
print(
    f"ETH observations: {len(eth_data):,} ({eth_data['timestamp'].min()} → {eth_data['timestamp'].max()})"
)

# CoinGecko 免费层只覆盖 365 日，因此合并区间受 ETH 数据覆盖范围限制
data = tvl_data.join(eth_data, on="timestamp", how="inner").sort("timestamp")
print(
    f"Combined dataset: {data.shape}, range: {data['timestamp'].min()} → {data['timestamp'].max()}"
)
data.tail(5)

# %% [markdown]
# ---
#
# ## 第 2 节：信号质量评估
#
# 首要问题是：**该数据能否预测收益率？**
#
# 计算内容：
# - 信息系数（IC）：信号与远期收益率的相关性；
# - 信号衰减：预测能力以多快速度衰减；
# - 市场状态分析：信号在不同市场条件下是否有效。

# %%
# 构造特征与远期收益率
analysis = (
    data.with_columns(
        [
            # TVL 动量信号
            pl.col("tvl_bn").pct_change(7).alias("tvl_growth_7d"),
            pl.col("tvl_bn").pct_change(30).alias("tvl_growth_30d"),
            (
                (pl.col("tvl_bn") - pl.col("tvl_bn").rolling_mean(90))
                / pl.col("tvl_bn").rolling_std(90)
            ).alias("tvl_zscore"),
            # 不同预测周期的远期收益率
            pl.col("eth_price").pct_change(7).shift(-7).alias("fwd_return_7d"),
            pl.col("eth_price").pct_change(14).shift(-14).alias("fwd_return_14d"),
            pl.col("eth_price").pct_change(30).shift(-30).alias("fwd_return_30d"),
            pl.col("eth_price").pct_change(60).shift(-60).alias("fwd_return_60d"),
        ]
    )
    .filter(pl.col("tvl_growth_30d").is_not_null())
    .filter(pl.col("fwd_return_30d").is_not_null())
)

print(f"Analysis dataset: {analysis.shape}")

# %% [markdown]
# 经典 t 统计量在此无效：远期收益率区间天然重叠，例如每个 30 日远期收益率与下一样本
# 共享 29 日，因此产生强自相关，并夸大未经修正的显著性。下方 IC 只是筛选诊断，不是假设
# 检验。正式推断应使用 HAC/Newey-West 标准误，或在不重叠样本上执行区块自助法。

# %%
signals = ["tvl_growth_7d", "tvl_growth_30d", "tvl_zscore"]
horizons = ["fwd_return_7d", "fwd_return_14d", "fwd_return_30d", "fwd_return_60d"]

ic_long = pl.concat(
    [
        analysis.select(
            pl.lit(s).alias("signal"),
            pl.lit(h).alias("horizon"),
            pl.corr(s, h).alias("IC"),
            pl.col(s).is_not_null().sum().alias("n_obs"),
        )
        for s in signals
        for h in horizons
    ]
)
ic_df = ic_long.filter(pl.col("n_obs") > 30)
ic_df

# %%
# 构造 IC 热力图，即信号 × 预测周期
# 将数据整理为热力图所需的形状
signal_order = ["tvl_growth_7d", "tvl_growth_30d", "tvl_zscore"]
horizon_order = ["fwd_return_7d", "fwd_return_14d", "fwd_return_30d", "fwd_return_60d"]

# 构造矩阵
ic_matrix = []
for signal in signal_order:
    row = []
    for horizon in horizon_order:
        ic_val = ic_df.filter((pl.col("signal") == signal) & (pl.col("horizon") == horizon))[
            "IC"
        ].to_list()
        row.append(ic_val[0] if ic_val else 0)
    ic_matrix.append(row)

# %%
# 整理标签
signal_labels = ["TVL Growth 7d", "TVL Growth 30d", "TVL Z-Score"]
horizon_labels = ["7d", "14d", "30d", "60d"]

# 使用自定义色阶构造热力图
fig = go.Figure(
    data=go.Heatmap(
        z=ic_matrix,
        x=horizon_labels,
        y=signal_labels,
        colorscale=[
            [0.0, "#C62828"],  # 负 IC，红色
            [0.5, "#F5F5F5"],  # IC 为零，中性色
            [1.0, "#2E7D32"],  # 正 IC，绿色
        ],
        zmid=0,  # 色阶以 0 为中心
        text=[[f"{v:.3f}" for v in row] for row in ic_matrix],
        texttemplate="%{text}",
        textfont={"size": 14, "color": "black"},
        colorbar=dict(title="IC", tickformat=".2f"),
    )
)

fig.update_layout(
    title="IC Reverses Sign with Horizon for the TVL Z-Score",
    xaxis_title="Forward Return Horizon",
    yaxis_title="Signal",
    height=350,
    template="plotly_white",
)
fig.show()

# %%
ic_df.sort(pl.col("IC").abs(), descending=True).head(3)

# %%
# 按预测周期绘制 IC，即信号衰减
pivot_data = ic_df.filter(pl.col("signal") == "tvl_growth_30d")

fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=[h.replace("fwd_return_", "") for h in pivot_data["horizon"]],
        y=pivot_data["IC"],
        text=[f"{ic:.3f}" if ic is not None else "N/A" for ic in pivot_data["IC"]],
        textposition="auto",
        marker_color=COLORS["blue"],
    )
)

fig.update_layout(
    title="TVL 30-Day Growth Signal Peaks at Mid Horizon, Decays Past 60 Days",
    xaxis_title="Forward Return Horizon",
    yaxis_title="Information Coefficient",
    height=400,
    template="plotly_white",
)
fig.show()

# %% [markdown]
# ### Rolling IC 稳定性
#
# 单点估计会掩盖市场状态依赖性。下一个单元在合并样本上使用 180 日滚动窗口，展示 IC 的
# 实际波动程度。

# %%
rolling_window = 180
rolling_ic_df = pl.DataFrame(
    {
        "timestamp": analysis["timestamp"][rolling_window:],
        "rolling_ic": [
            analysis.slice(i - rolling_window, rolling_window)
            .select(pl.corr("tvl_growth_30d", "fwd_return_30d"))
            .item()
            for i in range(rolling_window, len(analysis))
        ],
    }
).filter(pl.col("rolling_ic").is_not_null())

ic_mean = rolling_ic_df["rolling_ic"].mean()
ic_std = rolling_ic_df["rolling_ic"].std()
ic_positive_pct = (rolling_ic_df["rolling_ic"] > 0).mean()

rolling_ic_df.select(
    pl.lit(rolling_window).alias("window_days"),
    pl.lit(len(rolling_ic_df)).alias("n_windows"),
    pl.col("rolling_ic").mean().round(3).alias("mean_ic"),
    pl.col("rolling_ic").std().round(3).alias("std_ic"),
    (pl.col("rolling_ic") > 0).mean().round(3).alias("share_positive"),
)

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=rolling_ic_df["timestamp"],
        y=rolling_ic_df["rolling_ic"],
        name="Rolling IC",
        line=dict(color=COLORS["slate"], width=1.5),
        fill="tozeroy",
        fillcolor="rgba(4, 138, 129, 0.2)",
    )
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.add_hline(
    y=ic_mean,
    line_dash="dot",
    line_color=COLORS["blue"],
    annotation_text=f"Mean: {ic_mean:.3f}",
)

# 为正负区域增加色带
fig.add_hrect(y0=0, y1=0.2, fillcolor=COLORS["positive"], opacity=0.05)
fig.add_hrect(y0=-0.2, y1=0, fillcolor=COLORS["negative"], opacity=0.05)

fig.update_layout(
    title="Rolling 180-Day IC Crosses Zero — Signal Is Regime-Dependent",
    xaxis_title="Date",
    yaxis_title="Information Coefficient",
    height=400,
    template="plotly_white",
)
fig.show()

# %% [markdown]
# ---
#
# ## 第 3 节：数据质量评估
#
# 除信号质量外，还需评估数据本身：
# - **覆盖范围**：覆盖何种时间区间、资产与区块链；
# - **数据缺口**：是否存在缺失数据或前后不一致；
# - **方法说明**：TVL 如何计算，包含或排除哪些内容；
# - **时点数据**：能否在不引入前视偏差的情况下重建历史视图。

# %% [markdown]
# DefiLlama 序列始于 2017 年 9 月，当时总 TVL 只有数十万美元。将样本限制在 2019 年以后、
# TVL 超过 1 亿美元的时期，可排除早期曲线噪声，使数据缺口与极端变动统计量更能代表信号
# 实际可交易的现代市场阶段。

# %%
tvl_modern = tvl_data.filter(pl.col("tvl_bn") >= 0.1).sort("timestamp")
date_gaps = tvl_modern.with_columns(
    (pl.col("timestamp") - pl.col("timestamp").shift(1)).dt.total_days().alias("days_gap")
)
gaps = date_gaps.filter(pl.col("days_gap") > 1)
extreme_changes = tvl_modern.with_columns(
    pl.col("tvl_bn").pct_change().alias("daily_change")
).filter(pl.col("daily_change").abs() > 0.20)

tvl_modern.select(
    pl.col("timestamp").min().alias("start"),
    pl.col("timestamp").max().alias("end"),
    pl.len().alias("n_obs"),
    pl.col("tvl_bn").min().round(2).alias("min_bn"),
    pl.col("tvl_bn").max().round(1).alias("max_bn"),
    pl.col("tvl_bn").mean().round(1).alias("mean_bn"),
    pl.lit(tvl_modern["tvl_usd"].null_count()).alias("nulls"),
    pl.lit(len(gaps)).alias("date_gaps"),
    pl.lit(len(extreme_changes)).alias("daily_moves_gt_20pct"),
)


# %% [markdown]
# 加权综合得分只是教学用框架，不是经过校准的指标。下方权重来自本章评分标准，绝对分数
# 只有在与采用同一标准的其他数据集比较时才有意义。覆盖范围上限为 25 分，因为对使用一年
# 留出期的策略而言，超过五年的历史带来的边际证据很少。时点数据项为 15 分，因为历史回填
# 风险是夸大另类数据回测表现最常见的来源。


# %%
@dataclass
class DataQualityMetrics:
    coverage_years: float
    missing_pct: float
    gap_days: int
    extreme_moves_pct: float
    methodology_transparent: bool
    pit_available: bool

    @property
    def score(self) -> float:
        return min(
            100.0,
            min(25.0, self.coverage_years * 5)
            + max(0.0, 25.0 - self.missing_pct * 100)
            + max(0.0, 20.0 - self.extreme_moves_pct * 100)
            + (15 if self.methodology_transparent else 0)
            + (15 if self.pit_available else 0),
        )


coverage_years = (tvl_modern["timestamp"].max() - tvl_modern["timestamp"].min()).days / 365
missing_pct = tvl_modern["tvl_usd"].null_count() / len(tvl_modern)
extreme_pct = len(extreme_changes) / len(tvl_modern)

quality = DataQualityMetrics(
    coverage_years=coverage_years,
    missing_pct=missing_pct,
    gap_days=int(gaps["days_gap"].max()) if len(gaps) > 0 else 0,
    extreme_moves_pct=extreme_pct,
    methodology_transparent=True,  # docs.llama.fi 记录 TVL 汇总方法
    pit_available=False,  # 无历史版本端点；历史数据可能修订
)

pl.DataFrame(
    {
        "dimension": [
            "coverage_years",
            "missing_pct",
            "max_gap_days",
            "extreme_moves_pct",
            "methodology_transparent",
            "pit_available",
            "composite_score",
        ],
        "value": [
            f"{quality.coverage_years:.1f}",
            f"{quality.missing_pct:.2%}",
            str(quality.gap_days),
            f"{quality.extreme_moves_pct:.2%}",
            str(quality.methodology_transparent),
            str(quality.pit_available),
            f"{quality.score:.0f}/100",
        ],
    }
)

# %% [markdown]
# ---
#
# ## 第 4 节：法律与合规评估
#
# 另类数据可能带来法律风险，重点考虑：
# - **来源合法性**：数据是否合法取得；
# - **MNPI 风险**：是否可能构成重大非公开信息；
# - **使用权**：是否存在使用限制。

# %% [markdown]
# 法律审查属于定性评估，并遵循一票否决逻辑：任何严重风险标记，例如未授权抓取或 MNPI
# 暴露，都优先于其他量化得分。下方评分表记录 DefiLlama 数据源的四项标准输入：来源
# 合法性、MNPI 暴露、使用限制与司法辖区说明。

# %%
legal = {
    "data_source": "DefiLlama (defillama.com)",
    "source_type": "Public",
    "mnpi_risk": "Low",
    "mnpi_reasoning": (
        "TVL is computed from on-chain transactions visible to anyone with an "
        "RPC endpoint; DefiLlama aggregates publicly verifiable state without "
        "insider access."
    ),
    "usage_restrictions": "Attribution requested; API rate limits apply",
    "jurisdictional_issues": (
        "Crypto regulation varies by jurisdiction; institutional use typically "
        "requires a compliance sign-off on the underlying smart-contract exposure."
    ),
}

pl.DataFrame(
    {
        "dimension": list(legal.keys()),
        "value": list(legal.values()),
    }
)

# %% [markdown]
# ---
#
# ## 第 5 节：商业可行性评估
#
# 免费数据同样有成本，包括接入时间、维护成本与机会成本。这里计算信号是否足以覆盖该投资。

# %% [markdown]
# 免费数据的成本包括接入工时、持续维护，以及从其他研究任务转移过来的工程投入。盈亏平衡
# alpha 是覆盖**年度总成本**所需的交易毛收益，并按实际部署该信号的 AUM 比例缩放。下方
# 3 倍投资回报目标较为保守；研究预算通常要求收益成本比达到一定倍数，才会继续投入。


# %%
def calculate_required_alpha(
    data_cost: float,
    annual_hours: float,
    hourly_rate: float,
    aum: float,
    allocation_pct: float = 0.10,
    target_roi: float = 3.0,
) -> dict:
    total_cost = data_cost + annual_hours * hourly_rate
    allocated_capital = aum * allocation_pct
    required_alpha_bps = (total_cost * target_roi / allocated_capital) * 10_000
    return {
        "total_annual_cost": total_cost,
        "allocated_capital": allocated_capital,
        "required_alpha_bps": required_alpha_bps,
    }


integration_hours = 40
maintenance_hours = 20
hourly_rate = 150
annual_hours = integration_hours + maintenance_hours

cost_table = pl.DataFrame(
    [
        {
            "fund_size": label,
            "aum_usd": aum,
            **calculate_required_alpha(0, annual_hours, hourly_rate, aum),
        }
        for label, aum in [
            ("Small ($10M)", 10_000_000),
            ("Mid ($50M)", 50_000_000),
            ("Large ($500M)", 500_000_000),
        ]
    ]
).with_columns(
    pl.col("required_alpha_bps").round(1),
    pl.col("total_annual_cost").cast(pl.Int64),
    pl.col("allocated_capital").cast(pl.Int64),
)
cost_table

# %% [markdown]
# 没有完整策略设计时，IC 大小不能直接转换为以基点计量的 alpha。从 IC 到实际损益之间，
# 还需考虑投资组合构建、换手率、交易成本、风险模型与容量约束。下方数值只是筛选诊断，
# 用于判断是否值得进一步开发原型，而不是可部署的业绩估计。

# %%
best_ic = ic_df["IC"].abs().max()
avg_ic = ic_df["IC"].abs().mean()

pl.DataFrame(
    {
        "metric": [
            "data_cost_usd_per_year",
            "integration_cost_usd_per_year",
            "best_abs_ic",
            "average_abs_ic",
            "rolling_ic_share_positive",
        ],
        "value": [
            "0",
            f"{annual_hours * hourly_rate:,}",
            f"{best_ic:.3f}",
            f"{avg_ic:.3f}",
            f"{ic_positive_pct:.1%}",
        ],
    }
)

# %% [markdown]
# ---
#
# ## 第 6 节：最终评估汇总
#
# 汇总全部组成部分，形成有证据支持的判断。

# %%
# 在单个单元中构造四面板仪表盘，避免行内绘图后端捕捉渐进渲染的中间状态，出现只显示
# 第一或前两个仪表的问题，即 `feedback_split_cell_figure_bug`。
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=(
        "Signal Quality (IC)",
        "Data Quality Score",
        "IC Stability Over Time",
        "Cost-Benefit Analysis",
    ),
    specs=[
        [{"type": "indicator"}, {"type": "indicator"}],
        [{"type": "scatter"}, {"type": "bar"}],
    ],
    vertical_spacing=0.28,
    horizontal_spacing=0.12,
)

# 信号质量仪表
fig.add_trace(
    go.Indicator(
        mode="gauge+number",
        value=avg_ic * 100,  # 转为百分比，便于阅读
        title={"text": "Average |IC| × 100"},
        gauge={
            "axis": {"range": [0, 10]},
            "bar": {"color": COLORS["blue"]},
            "steps": [
                {"range": [0, 2], "color": COLORS["negative"]},
                {"range": [2, 5], "color": "#FFC107"},
                {"range": [5, 10], "color": COLORS["positive"]},
            ],
            "threshold": {
                "line": {"color": "black", "width": 2},
                "thickness": 0.75,
                "value": avg_ic * 100,
            },
        },
    ),
    row=1,
    col=1,
)

# 数据质量仪表
fig.add_trace(
    go.Indicator(
        mode="gauge+number",
        value=quality.score,
        title={"text": "Data Quality"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": COLORS["slate"]},
            "steps": [
                {"range": [0, 50], "color": COLORS["negative"]},
                {"range": [50, 75], "color": "#FFC107"},
                {"range": [75, 100], "color": COLORS["positive"]},
            ],
        },
    ),
    row=1,
    col=2,
)

# 滚动 IC 与成本收益面板
fig.add_trace(
    go.Scatter(
        x=rolling_ic_df["timestamp"],
        y=rolling_ic_df["rolling_ic"],
        mode="lines",
        name="Rolling IC",
        line=dict(color=COLORS["slate"], width=2),
        fill="tozeroy",
        fillcolor="rgba(4, 138, 129, 0.2)",
        showlegend=False,
    ),
    row=2,
    col=1,
)
# 在滚动 IC 子图上增加零线。混合类型的 `make_subplots` 将第 2 行第 1 列的散点图放在主
# 横纵轴上；指标子图不占用编号坐标轴，因此通过 `x domain` 直接引用第一个散点图坐标轴。
fig.add_shape(
    type="line",
    x0=0,
    x1=1,
    y0=0,
    y1=0,
    xref="x domain",
    yref="y",
    line=dict(dash="dash", color=COLORS["neutral"]),
)

risk_to_score = {"Low": 100, "Medium": 50, "High": 20, "Critical": 0}
dimension_names = ["Signal", "Data", "Legal", "Commercial"]
dimension_scores = [
    min(100, avg_ic * 1000),
    quality.score,
    risk_to_score[legal["mnpi_risk"]],
    85,  # 免费数据；以中型基金计，工程成本约 9K 美元/年
]
dimension_colors = [
    COLORS["positive"] if s >= 60 else (COLORS["amber"] if s >= 40 else COLORS["negative"])
    for s in dimension_scores
]

fig.add_trace(
    go.Bar(
        x=dimension_names,
        y=dimension_scores,
        marker_color=dimension_colors,
        text=[f"{s:.0f}" for s in dimension_scores],
        textposition="outside",
        showlegend=False,
    ),
    row=2,
    col=2,
)

fig.update_layout(
    height=750,
    title="Four-Dimension Evaluation Dashboard — DefiLlama TVL",
    template="plotly_white",
    margin=dict(t=90, b=60, l=60, r=60),
)
# 强制滚动 IC 子图，即第 2 行第 1 列的横轴按日期时间渲染。混合类型的 `make_subplots`
# 组合指标图、散点图与柱状图时，如果先添加图形轨迹再处理布局，子图横轴可能默认使用数值型
# Unix 纪元刻度；下方显式指定类型与范围，将其固定到实际数据区间。
_ts_min = rolling_ic_df["timestamp"].min()
_ts_max = rolling_ic_df["timestamp"].max()
fig.update_xaxes(type="date", range=[_ts_min, _ts_max], row=2, col=1)
fig.update_yaxes(title_text="Rolling IC", row=2, col=1)
fig.update_yaxes(title_text="Dimension Score (0–100)", range=[0, 110], row=2, col=2)
fig.show()

# %% [markdown]
# ### 证据汇总
#
# 该框架记录测量结果，而不直接给出单一答案。下表汇总四个维度的发现及最重要的限制条件，
# 供研究负责人判断是投入 TVL 原型，还是终止研究。

# %%
evidence_summary = pl.DataFrame(
    {
        "dimension": ["Signal", "Data", "Legal", "Commercial"],
        "headline_metric": [
            f"avg |IC| {avg_ic:.3f}, best |IC| {best_ic:.3f}",
            f"{quality.score:.0f}/100 (coverage {quality.coverage_years:.1f}y, missing {quality.missing_pct:.1%})",
            f"MNPI risk {legal['mnpi_risk']} (public on-chain data)",
            f"~${annual_hours * hourly_rate:,}/yr engineering, $0 data fees",
        ],
        "binding_caveat": [
            f"Rolling IC mean {ic_mean:+.3f}, positive in {ic_positive_pct:.0%} of windows; sign reverses with horizon — likely contrarian rather than directional",
            "No point-in-time vintages — historical revisions can backfill, inflating any backtest",
            "Crypto regulation varies by jurisdiction; institutional deployment requires compliance review of underlying smart-contract exposure",
            f"Required alpha at small fund (10% allocation, 3× ROI) is {cost_table.filter(pl.col('fund_size') == 'Small ($10M)')['required_alpha_bps'].item():.1f} bps — small funds carry the cost-recovery burden",
        ],
    }
)
evidence_summary

# %% [markdown]
# 证据解读：
#
# - **信号**维度在强度上通过初筛，`avg |IC|` 超过 0.05；但滚动窗口分析表明它依赖市场
#   状态，且符号随预测周期翻转，更符合均值回归 alpha，而不是方向性 alpha。原型研究应先
#   测试反转设定，再测试动量设定；
# - **数据**维度在覆盖率与完整性上得分较高，但时点数据可用性不通过；这是生产级回测的
#   关键限制。要么从现在开始建立历史快照档案，要么接受历史业绩可能偏乐观；
# - **法律**维度中，DefiLlama 数据源本身较为清晰。机构部署的阻力来自对底层智能合约敞口
#   的下游合规审查，而不是数据获取；
# - **商业**维度在规模较大时较宽松，在 AUM 较小时成本负担明显。是否启动项目，应由
#   盈亏平衡计算驱动。
#
# 任一维度单独都不足以做最终判断。投入原型开发前，应与策略假设及基金的研究预算约束
# 一并考虑。

# %% [markdown]
# ---
#
# ## 核心结论
#
# 1. **IC 矩阵显示符号随预测周期翻转**：在合并样本区间内，TVL z-score 在 60 日预测周期
#    上达到 IC=-0.28。信号强度较高，但符合均值回归，而不是方向性 alpha。30 日 TVL 增长
#    信号在 14 日预测周期附近达到峰值，60 日后衰减；
# 2. **滚动 IC 稳定性是关键判别依据**：如果 180 日滚动均值接近零、部分区间转负，且正值
#    窗口比例在 50% 左右，则接近 0.10 的单点估计信息有限。应同时记录单点 IC、滚动均值
#    与正值占比，不能只报告摘要指标；
# 3. **综合得分只是一套辅助框架**：数据质量的 0 至 100 分只适合与采用同一评分标准的其他数据集
#    比较。这里的关键约束是缺少时点历史版本，而不是摘要得分；
# 4. **法律许可必要但不充分**：公开链上数据不构成 MNPI，但机构部署仍需对底层智能合约
#    敞口做合规审查；
# 5. **成本回收随 AUM 变化**：免费数据每年仍约需 9,000 美元工程成本。小型基金需要三位数
#    基点 alpha 才能覆盖，大型基金只需个位数。
#
# ## 应用该评估框架
#
# 同一流程可用于任意另类数据候选项：
#
# 1. 加载真实历史，不要只在理论上讨论可用性；
# 2. 同时计算信号强度与稳定性，即单点 IC、滚动 IC，以及符号随预测周期的变化；
# 3. 使用相同维度评估数据质量，并将综合得分视为相对指标；
# 4. 记录法律与合规状况，不仅包括数据获取，也包括下游合规约束；
# 5. 按相应基金规模计算盈亏平衡 alpha；
# 6. 向研究负责人呈现四个维度的证据，由其结合策略假设做最终判断。
