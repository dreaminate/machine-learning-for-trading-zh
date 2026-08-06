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
# # 期货持仓：CFTC Commitments of Traders 分析
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.3 节的跨资产基本面数据
#
# ## 本节目的
#
# 本 notebook 演示如何获取 CFTC Commitments of Traders（COT，交易者持仓）数据，
# 用于跟踪期货市场中的机构持仓。COT 报告按周提供各类交易者的持仓快照，可为期货
# 交易策略和反转指标提供有价值的情绪信号。
#
# ## 学习目标
#
# 完成本节后，你应当能够：
# - 理解 COT 报告结构和交易者分类；
# - 使用 `ml4t-data` 获取期货品种的 COT 数据；
# - 计算净持仓和 z-score；
# - 识别可用于反转信号的极端持仓；
# - 将 COT 数据与价格数据结合，构造策略特征。
#
# ## 前后衔接
#
# - **上游**：`data/futures/positioning/cot_download.py`（CFTC COT 周频免费报告）；
# - **下游**：第 8 章 `futures_features.py`、第 16 章期货策略；
# - **相关内容**：`macro_data_alignment.py`（宏观数据时点信号）。
#
# ## COT 数据为何重要
#
# COT 数据**免费**，并可提供以下独特信息：
# - **机构持仓**：对冲基金和资产管理机构正在如何配置？
# - **商业套期保值**：生产者或消费者的套期保值是否异常？
# - **群体行为**：投机者持仓是否过于极端，可否形成反转信号？
#
# ---

# %%
"""期货持仓：利用 CFTC Commitments of Traders 分析跟踪机构持仓并构造反转信号。"""

import warnings

warnings.filterwarnings("ignore")


# 可视化
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils.style import COLORS

# %% tags=["parameters"]
# 生产默认值；Papermill 在 CI 中注入覆盖参数


# %%
def keep_largest_contract(df: pl.DataFrame) -> pl.DataFrame:
    """删除重复的 ``(product, report_date)`` 记录。

    CFTC 对每个品种同时发布 ``Futures Only`` 与 ``Combined Futures+Options`` 面板；
    批量下载器把两者写入同一 parquet，因此每个 ``report_date`` 会有两行。组合面板的
    open interest 明显更大，也是本持仓分析采用的规范序列，因此保留该行。
    """
    return (
        df.sort(["product", "report_date", "open_interest"], descending=[False, False, True])
        .unique(subset=["product", "report_date"], keep="first")
        .sort("report_date")
    )


# %% [markdown]
# ---
#
# ## 第 1 节：理解 COT 报告
#
# CFTC 每周发布 COT 报告，披露截至周二的持仓。报告通常在周五**美东时间 15:30**
# 发布，节假日可能导致延迟。对于日频 bar 回测，一种保守做法是从下一个交易日开始
# 使用该信息，即在周二基础上增加 6 个日历日。
#
# 与交易研究相关的报告主要有两类：
#
# ### 报告类型
#
# | 报告 | 覆盖范围 | 主要分类 |
# |------|----------|----------|
# | **TFF** (Traders in Financial Futures) | 金融期货 | Dealer、Asset Manager、Leveraged Money |
# | **Disaggregated** | 商品期货 | Commercial、Managed Money、Swap Dealer |
#
# ### 交易者分类
#
# **金融期货（TFF）**：
# - **Dealer/Intermediary**：银行、swap dealer（做市商）；
# - **Asset Manager**：养老金、共同基金（机构投资者）；
# - **Leveraged Money**：对冲基金、CTA（投机者）；
# - **Other Reportables**：其他大型交易者；
# - **Non-Reportables**：小型交易者（零售交易者）。
#
# **商品期货（Disaggregated）**：
# - **Commercial（Producer/Merchant）**：实物商品套期保值者；
# - **Swap Dealer**：金融中介机构；
# - **Managed Money**：对冲基金、CTA；
# - **Other Reportables**：其他大型交易者。
#
# ### 核心观点
#
# **Commercial** 通过套期保值管理实物敞口，通常掌握较多产业信息；**Speculator**
# （Leveraged Money、Managed Money）则押注价格方向。投机者持仓达到极端水平后，
# 市场往往出现反转。
#
# %% [markdown]
# ---
#
# ## 第 2 节：`ml4t-data` COT 模块

# %%
from ml4t.data.cot import PRODUCT_MAPPINGS

from data.futures.loader import load_cot

print(f"Supported products: {len(PRODUCT_MAPPINGS)}")

# %%
categories = {
    "Equity Index": ["ES", "NQ", "RTY", "YM"],
    "Currency": ["6E", "6J", "6B", "6C", "6A"],
    "Interest Rate": ["ZN", "ZB", "ZF", "ZT"],
    "Energy": ["CL", "NG", "RB", "HO"],
    "Metals": ["GC", "SI", "HG", "PL"],
    "Agricultural": ["ZC", "ZW", "ZS", "ZM", "ZL"],
    "Crypto": ["BTC", "ETH"],
    "Volatility": ["VX"],
}

for category, products in categories.items():
    available = [p for p in products if p in PRODUCT_MAPPINGS]
    print(f"{category}:")
    for p in available:
        info = PRODUCT_MAPPINGS[p]
        print(f"  {p:5}  {info.description}  ({info.report_type[:4]})")
    print()

# %% [markdown]
# ---
#
# ## 第 3 节：加载 COT 数据
#
# `data/futures/positioning/cot_download.py` 把 COT 数据写入
# `$ML4T_DATA_PATH/futures/positioning/cot/{PRODUCT}.parquet`，本节通过
# `load_cot()` 读取。

# %%
es_cot = keep_largest_contract(
    load_cot(products=["ES"], start_date="2020-01-01", end_date="2024-12-31")
)

print(f"Shape: {es_cot.shape}")
print(f"Date range: {es_cot['report_date'].min()} to {es_cot['report_date'].max()}")
print(f"Columns: {es_cot.columns}")
es_cot.head()


# %% [markdown]
# ### COT 数据字段
#
# | 字段 | 说明 | 信号含义 |
# |------|------|----------|
# | `open_interest` | 未平仓合约总量 | 流动性、信念强度 |
# | `lev_money_long` | 对冲基金多头持仓 | 投机者情绪 |
# | `lev_money_short` | 对冲基金空头持仓 | 投机者情绪 |
# | `lev_money_net` | 多头减空头 | 投机者净持仓 |
# | `asset_mgr_net` | 资产管理机构净持仓 | 机构持仓 |
# | `dealer_net` | Dealer 净持仓 | 做市商资金流 |

# %%
cl_cot = keep_largest_contract(
    load_cot(products=["CL"], start_date="2020-01-01", end_date="2024-12-31")
)
# Disaggregated 报告使用 ``managed_money_*`` 而非 ``lev_money_*``，此处统一列名，
# 供下游分析使用。
cl_cot = cl_cot.with_columns(pl.col("managed_money_net").alias("lev_money_net"))

print(f"Shape: {cl_cot.shape}")
print(f"Columns (note different categories): {cl_cot.columns}")
cl_cot.head()

# %% [markdown]
# ---
#
# ## 第 4 节：持仓分析
#
# 计算 z-score，以识别极端持仓。


# %%
def calculate_positioning_zscore(
    df: pl.DataFrame,
    net_column: str,
    window: int = 52,  # 约 1 年周频数据
) -> pl.DataFrame:
    """计算净持仓的 z-score。

    z-score 可用于识别持仓相对历史达到极端水平的时期：
    - Z > 2：非常看涨，可能处于超买状态；
    - Z < -2：非常看跌，可能处于超卖状态。
    """
    return df.with_columns(
        [
            pl.col(net_column).rolling_mean(window).alias(f"{net_column}_mean"),
            pl.col(net_column).rolling_std(window).alias(f"{net_column}_std"),
        ]
    ).with_columns(
        [
            # 计算 z-score，并防止标准差为零
            pl.when(pl.col(f"{net_column}_std") > 0)
            .then((pl.col(net_column) - pl.col(f"{net_column}_mean")) / pl.col(f"{net_column}_std"))
            .otherwise(0.0)
            .alias(f"{net_column}_zscore"),
        ]
    )


# %%
es_with_zscore = calculate_positioning_zscore(es_cot, "lev_money_net")

extreme_long = es_with_zscore.filter(pl.col("lev_money_net_zscore") > 2)
extreme_short = es_with_zscore.filter(pl.col("lev_money_net_zscore") < -2)

print(f"Extreme Long readings (z > 2):  {len(extreme_long)}")
print(f"Extreme Short readings (z < -2): {len(extreme_short)}")
es_with_zscore.select(["report_date", "lev_money_net", "lev_money_net_zscore"]).tail(10)

# %% [markdown]
# ---
#
# ## 第 5 节：持仓可视化

# %%
# 绘制 Leveraged Funds 净持仓
es_pd = es_with_zscore.to_pandas()

# %%
# 在同一单元中构造两个面板；拆分到不同单元会产生只含上方面板的中间渲染结果
# （feedback_split_cell_figure_bug）。
fig = make_subplots(
    rows=2,
    cols=1,
    subplot_titles=(
        "E-mini S&P 500: Leveraged Money Net Positioning",
        "Positioning Z-Score (52-week rolling)",
    ),
    row_heights=[0.6, 0.4],
    vertical_spacing=0.12,
)

# 净持仓
fig.add_trace(
    go.Scatter(
        x=es_pd["report_date"],
        y=es_pd["lev_money_net"],
        mode="lines",
        name="Lev Money Net",
        line=dict(color=COLORS["blue"], width=1.5),
        fill="tozeroy",
        fillcolor="rgba(46, 64, 87, 0.3)",
    ),
    row=1,
    col=1,
)

# 零轴
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)

# 带色带的 z-score
fig.add_trace(
    go.Scatter(
        x=es_pd["report_date"],
        y=es_pd["lev_money_net_zscore"],
        mode="lines",
        name="Z-Score",
        line=dict(color=COLORS["slate"], width=2),
    ),
    row=2,
    col=1,
)

# 添加极端区间阴影
fig.add_hrect(y0=2, y1=4, fillcolor=COLORS["negative"], opacity=0.1, row=2, col=1)
fig.add_hrect(y0=-4, y1=-2, fillcolor=COLORS["positive"], opacity=0.1, row=2, col=1)

# 极端阈值
fig.add_hline(y=2, line_dash="dot", line_color=COLORS["negative"], row=2, col=1)
fig.add_hline(y=-2, line_dash="dot", line_color=COLORS["positive"], row=2, col=1)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)

fig.update_layout(
    height=600,
    title="ES Leveraged Money: Net Positioning and 52-Week Z-Score",
    template="plotly_white",
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
fig.update_yaxes(title_text="Net Contracts", row=1, col=1)
fig.update_yaxes(title_text="Z-Score", row=2, col=1)
fig.show()

# %% [markdown]
# ---
#
# ## 第 6 节：基于 COT 的交易信号
#
# COT 数据可以生成多类信号：
#
# ### 信号类型
#
# | 信号 | 说明 | 典型用法 |
# |------|------|----------|
# | **Contrarian** | 对极端持仓反向操作 | Z-score > 2 时生成卖出信号 |
# | **Momentum** | 跟随 smart money | 跟踪 Commercial 持仓 |
# | **Divergence** | Commercial 与 Speculator 的分歧 | 两者方向不一致时使用 |
# | **Extreme Change** | 持仓快速变化 | 周度变化较大时使用 |


# %%
def add_pit_available_date(df: pl.DataFrame, report_date_col: str = "report_date") -> pl.DataFrame:
    """为 COT 添加保守的 point-in-time 可用日期。

    COT 持仓对应周二，通常在周五美东时间 15:30 发布，节假日可能推迟。对日频 bar
    回测，可保守地把数据视为发布周后的下一个工作日才可用。若模型使用日内时间戳，
    应改为保存带时间与时区的可用时间戳。

    参数：
        df：包含 ``report_date`` 列的 DataFrame。
        report_date_col：报告日期列名。

    返回：
        添加 ``available_date`` 列后的 DataFrame。
    """
    return df.with_columns(
        # 保守处理：周二加 6 天得到下周一，确保不会在周五发布当日使用数据。
        # 应根据回测时间戳粒度调整该策略。
        (pl.col(report_date_col) + pl.duration(days=6)).alias("available_date")
    )


# %% [markdown]
# ### 生成基于 COT 的信号
# 根据投机者持仓的 z-score 计算反转信号和大幅变化信号。


# %%
def generate_cot_signals(df: pl.DataFrame, speculator_net: str = "lev_money_net") -> pl.DataFrame:
    """生成基于 COT 的交易信号。

    回测必须使用 ``available_date`` 而非 ``report_date``，以避免前视偏差。
    """
    # 添加 PIT 正确的 available_date
    df = add_pit_available_date(df)

    # 计算 z-score
    df = calculate_positioning_zscore(df, speculator_net)

    # 生成信号
    return df.with_columns(
        [
            # 反转信号：极端持仓预示市场反转
            pl.when(pl.col(f"{speculator_net}_zscore") > 2)
            .then(pl.lit(-1))
            .when(pl.col(f"{speculator_net}_zscore") < -2)
            .then(pl.lit(1))
            .otherwise(pl.lit(0))
            .alias("contrarian_signal"),
            # 周度持仓变化
            pl.col(speculator_net).diff().alias(f"{speculator_net}_change"),
        ]
    ).with_columns(
        [
            # 大幅变化信号：超过变化量的 1 个标准差
            pl.when(
                pl.col(f"{speculator_net}_change")
                > pl.col(f"{speculator_net}_change").rolling_std(26)
            )
            .then(pl.lit(1))
            .when(
                pl.col(f"{speculator_net}_change")
                < -pl.col(f"{speculator_net}_change").rolling_std(26)
            )
            .then(pl.lit(-1))
            .otherwise(pl.lit(0))
            .alias("large_change_signal"),
        ]
    )


# %%
es_signals = generate_cot_signals(es_cot)
contrarian_counts = es_signals.group_by("contrarian_signal").len().sort("contrarian_signal")
contrarian_counts

# %% [markdown]
# 近期信号：回测时必须按 `available_date`（增加 6 天）连接数据，而不能使用周二的
# `report_date`，从而避免信号使用 bar 结束后才发布的信息。

# %%
es_signals.select(
    [
        "report_date",
        "available_date",
        "lev_money_net",
        "lev_money_net_zscore",
        "contrarian_signal",
        "large_change_signal",
    ]
).tail(10)

# %% [markdown]
# ---
#
# ## 第 6.1 节：跨品种持仓比较
#
# 比较不同品种的持仓，可以观察跨资产情绪。

# %%
gc_cot = keep_largest_contract(
    load_cot(products=["GC"], start_date="2020-01-01", end_date="2024-12-31")
)
gc_cot = gc_cot.with_columns(pl.col("managed_money_net").alias("lev_money_net"))
print(f"Shape: {gc_cot.shape}")

# 为全部品种计算 z-score
es_z = calculate_positioning_zscore(es_cot, "lev_money_net")
cl_z = calculate_positioning_zscore(cl_cot, "lev_money_net")
gc_z = calculate_positioning_zscore(gc_cot, "lev_money_net")

# %%
# 构造跨品种比较图
fig = make_subplots(
    rows=3,
    cols=1,
    subplot_titles=(
        "E-mini S&P 500 (ES) - Equity Index",
        "Crude Oil (CL) - Energy",
        "Gold (GC) - Precious Metals",
    ),
    vertical_spacing=0.08,
    shared_xaxes=True,
)

for i, (df, name, color) in enumerate(
    [
        (es_z.to_pandas(), "ES", COLORS["blue"]),
        (cl_z.to_pandas(), "CL", COLORS["amber"]),
        (gc_z.to_pandas(), "GC", COLORS["slate"]),
    ],
    1,
):
    # z-score 曲线
    fig.add_trace(
        go.Scatter(
            x=df["report_date"],
            y=df["lev_money_net_zscore"],
            mode="lines",
            name=f"{name} Z-Score",
            line=dict(color=color, width=1.5),
        ),
        row=i,
        col=1,
    )

    # 极端区间色带
    fig.add_hrect(y0=2, y1=4, fillcolor=COLORS["negative"], opacity=0.1, row=i, col=1)
    fig.add_hrect(y0=-4, y1=-2, fillcolor=COLORS["positive"], opacity=0.1, row=i, col=1)
    fig.add_hline(y=2, line_dash="dot", line_color=COLORS["negative"], opacity=0.5, row=i, col=1)
    fig.add_hline(y=-2, line_dash="dot", line_color=COLORS["positive"], opacity=0.5, row=i, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], opacity=0.5, row=i, col=1)

# %%
fig.update_layout(
    height=700,
    title="Speculator Positioning Z-Scores Across Asset Classes",
    template="plotly_white",
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
fig.update_yaxes(title_text="Z-Score", range=[-4, 4])
fig.show()

# %%
latest = es_cot.sort("report_date").tail(1)
print(f"Latest Report: {latest['report_date'][0]}")
print("Net Positions by Trader Category:")
print(f"  Leveraged Money (Hedge Funds):  {latest['lev_money_net'][0]:>12,}")
print(f"  Asset Managers (Institutions):  {latest['asset_mgr_net'][0]:>12,}")
print(f"  Dealers (Market Makers):        {latest['dealer_net'][0]:>12,}")

# %%
# 可视化各交易者类别的时间序列
es_pd = es_cot.to_pandas()

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=es_pd["report_date"],
        y=es_pd["lev_money_net"],
        mode="lines",
        name="Leveraged Money",
        line=dict(color=COLORS["blue"], width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=es_pd["report_date"],
        y=es_pd["asset_mgr_net"],
        mode="lines",
        name="Asset Managers",
        line=dict(color=COLORS["slate"], width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=es_pd["report_date"],
        y=es_pd["dealer_net"],
        mode="lines",
        name="Dealers",
        line=dict(color=COLORS["amber"], width=2),
    )
)

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])

fig.update_layout(
    height=450,
    title="ES Net Positioning by Trader Category",
    template="plotly_white",
    xaxis_title="Report Date",
    yaxis_title="Net Contracts",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
fig.show()

# %% [markdown]
# **主要观察结果：**
# - **Leveraged Money**（对冲基金）的波动最大，并且通常采用趋势跟随策略；
# - **Asset Manager** 的持仓更平稳，反映较长期的机构资产配置；
# - **Dealer** 经常站在交易的另一侧，通过做市提供流动性；
# - 当所有类别的持仓方向一致时，可能表示持仓较为拥挤。

# %% [markdown]
# ---
#
# ## 第 7 节：`ml4t-data` 特征生成
#
# `ml4t-data` 提供了将 COT 数据与价格数据结合的工具。

# %%
sample_features = es_signals.select(
    [
        "report_date",
        "available_date",
        "lev_money_net_zscore",
        "contrarian_signal",
        "large_change_signal",
    ]
).with_columns(
    [
        # 其他候选特征
        pl.col("lev_money_net_zscore").shift(1).alias("zscore_lag1"),
        (pl.col("lev_money_net_zscore") - pl.col("lev_money_net_zscore").shift(1)).alias(
            "zscore_momentum"
        ),
    ]
)
sample_features.tail(10)

# %% [markdown]
# ---
#
# ## 第 8 节：小结
#
# ### 要点
#
# 1. **COT 数据免费**，可提供独特的机构持仓信息；
# 2. **两类报告**：TFF（金融期货）和 Disaggregated（商品期货）；
# 3. **z-score** 可识别极端持仓，用于构造反转信号；
# 4. **Commercial 与 Speculator**：跟踪所谓的“smart money”；
# 5. **发布滞后**：报告日期为周二，于周五 15:30 发布，日频回测必须增加 6 天滞后。
#
# ### 在本仓库中使用 COT
#
# 下载数据（按品种写入 `$ML4T_DATA_PATH/futures/positioning/cot/`）：
#
# ```bash
# python data/futures/positioning/cot_download.py                         # 全部品种，2020 年至当前年
# python data/futures/positioning/cot_download.py --products ES,CL,GC,ZN  # 指定品种
# python data/futures/positioning/cot_download.py --start-year 2010       # 扩展历史区间
# ```
#
# 在 notebook 中加载：
#
# ```python
# from data.futures.loader import load_cot
#
# es_cot = load_cot(products=["ES"], start_date="2020-01-01", end_date="2024-12-31")
# all_cot = load_cot()  # 加载本地已有的全部品种
# ```
#
# ### 与本书其他章节的衔接
#
# - **第 8 章**：将 COT 作为金融特征工程中的情绪特征；
# - **第 16 章**：使用持仓信号构建期货策略；
# - **第 19 章**：在组合风险监控中使用 COT。
