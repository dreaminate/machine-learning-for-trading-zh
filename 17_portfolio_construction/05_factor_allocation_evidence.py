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
# <a id="which-return-sources-actually-diversify-each-other"></a>
#
# # 哪些收益来源真正能够相互分散风险
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 配置器需要可以进行配置的资产；对于候选资产，有用的问题不是它是否获得了溢价，而是其他资产没有溢价时它是否仍能获得溢价。本 notebook 使用 AQR 和 Kenneth French 数据库中近一个世纪的因子收益，梳理已发表的相关证据。
#
# 本文将三个容易混为一谈的问题分开处理：因子溢价是否真实，并以适用于检验过数百个候选项的文献标准进行衡量；两个因子是否相互分散风险，以及这种关系是否有样本之外的原因；还有组合最需要因子收益时，该因子是否能发挥作用——现有证据可以描述这一问题，但不能对其进行检验。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 计算经过序列相关校正的因子平均收益 t 统计量，并根据相关文献测试过的候选数选择合适阈值进行判断。
# - 衡量不同资产类别中两个因子的相关性，并区分有结构性解释和没有结构性解释的相关关系。
# - 解读危机时期的窗口表，但不把事后选择的窗口当作任何检验。
# - 按因子发表日期划分其历史数据，并准确说明后半段表现较弱能够或不能说明什么。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# 第17章第17.4节（定义基线配置器）。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 无。本节数据均来自 AQR 和 Fama-French 已发表的序列，而非案例研究。

# %% [markdown]
# <a id="data-requirements"></a>
#
# ## 数据要求
#
# <a id="fama-french-data-automatic"></a>
#
# ### Fama-French 数据（自动获取）
# 首次使用时会自动从 Kenneth French 数据库获取数据。
#
# <a id="aqr-data-one-time-download-required"></a>
#
# ### AQR 数据（需要下载一次）
# 运行本 notebook 前必须下载一次 AQR 因子数据：
#
# ```python
# from ml4t.data.providers import AQRFactorProvider
# AQRFactorProvider.download()  # 从 AQR 下载约50 MB 的 Excel 文件
# ```
#
# 两个数据源均可免费用于学术和研究用途。

# %% [markdown]
# <a id="setup"></a>
#
# ## 准备

# %%
"""因子配置证据：评估已发表因子收益之间的分散化效果。"""

import importlib
import logging
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import structlog
from plotly.subplots import make_subplots
from scipy import stats

from utils import DATA_DIR
from utils.style import COLORS, ml4t_diverging, show_plotly_with_alt

structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))

# 数据提供器包会导入可选的 Oanda 代码，其中 Python 3.14 语法警告与这些因子提供器无关。这里只在导入该可选依赖时抑制警告。
with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    provider_module = importlib.import_module("ml4t.data.providers")

AQRFactorProvider = provider_module.AQRFactorProvider
FamaFrenchProvider = provider_module.FamaFrenchProvider


# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置的作用
#
# 无需选择日期范围：每个因子的历史长度取决于发布方已发布的数据，各因子之间有所不同，而图表应如实展示这一点，不应掩盖它。
#
# 可以选择的是证据门槛。下方设置两个阈值：一个是基于只检验过单一假设的传统阈值；另一个更高，是为搜索过大量候选项的研究文献所提出的阈值。第二部分将讨论应采用哪一个。

# %% tags=["parameters"]
DISCOVERY_T_THRESHOLD = 3.0
CONVENTIONAL_T_THRESHOLD = 2.0

# %% [markdown]
# <a id="initialize-data-providers"></a>
#
# ## 初始化数据提供器
#
# 下方所需数据由两个提供器提供：AQR Capital Management 以 Excel 工作簿形式发布长期和跨资产序列；Kenneth French 数据库则发布美国股票三因子、五因子和六因子序列。

# %%
try:
    aqr = AQRFactorProvider(data_path=DATA_DIR / "factors" / "aqr")
except FileNotFoundError as err:
    raise RuntimeError(
        "AQR factor data is required for this notebook. Run AQRFactorProvider.download() first."
    ) from err

# 重新获取 French 数据源归档文件，使本次有记录的运行实际执行下载和解析，而非仅确认本地缓存未过期。AQR 下载的工作簿是声明的规范输入，并会在证据包中另行核对。
ff = FamaFrenchProvider(cache_path=DATA_DIR / "factors" / "fama-french", use_cache=False)

print(f"AQR:    {len(aqr.list_datasets())} datasets in {len(aqr.list_categories())} categories")
print(f"French: {len(ff.list_datasets())} datasets in {len(ff.list_categories())} categories")

# %% [markdown]
# 这些提供器检查看起来很普通，但很重要，因为本 notebook 合并了多个历史跨度和命名约定不同的数据源。预先核验数据覆盖情况，可避免之后根据不匹配的样本期得出强结论。

# %% [markdown]
# <a id="load-core-factor-data"></a>
#
# ## 加载核心因子数据
#
# 加载以下核心因子数据集进行分析：
#
# 1. **Fama-French 因子**：FF3、FF5、动量（1926年至今）。
# 2. **AQR 股票因子**：QMJ 和 BAB。
# 3. **跨资产因子**：VME（1972年至今）、TSMOM（1985年至今）。
# 4. **长期历史数据**：Century of Factor Premia（本数据版本覆盖1926至2024年）。

# %%
# Fama-French 核心因子。
ff3 = ff.fetch("ff3")  # 市场、SMB、HML、RF
ff5 = ff.fetch("ff5")  # 增加 RMW、CMA
mom = ff.fetch("mom")  # 动量因子

# 按共同的月度时间戳连接已获取的数据源框架。
ff4 = ff3.join(mom, on="timestamp", how="inner")
ff6 = ff5.join(mom, on="timestamp", how="inner")

print(
    f"Three-factor:  {len(ff3):,} months, "
    f"{ff3['timestamp'].min():%Y-%m} to {ff3['timestamp'].max():%Y-%m}"
)
print(f"Five-factor:   {len(ff5):,} months")
print(f"Momentum:      {len(mom):,} months")

# %%
# AQR 因子（若可用）。
qmj = aqr.fetch("qmj_factors")
bab = aqr.fetch("bab_factors")
vme = aqr.fetch("vme_factors")
tsmom = aqr.fetch("tsmom")
century = aqr.fetch("century_premia")

for label, frame in (
    ("Quality minus junk", qmj),
    ("Betting against beta", bab),
    ("Value and momentum everywhere", vme),
    ("Time-series momentum", tsmom),
    ("Century of factor premia", century),
):
    print(f"{label:<32} {len(frame):>6,} months")
print(f"Longest history runs through {century['timestamp'].max():%Y-%m}")

# %% [markdown]
# <a id="return-units-and-conventions"></a>
#
# ## 收益单位和约定
#
# 这里的所有因子序列都是**月度小数收益**：0.01表示该月收益为1%。不同提供器采用不同方式处理单位，了解这一点很重要；否则混用两种格式会导致所有数值被悄悄放大或缩小100倍。
#
# - `FamaFrenchProvider` 在获取时会将以百分比发布的原始 French 数据除以100。
# - `AQRFactorProvider` 返回文件中的原始值，文件本身已经采用小数格式。
#
# 这些都是**当前版本的已发表研究序列**。提供器可能会修订、回填或延长历史数据。观测时间戳标识的是收益所属月份，而不是最终版本的研究序列何时向投资者公开。因此，本 notebook 展示的是历史证据，而非当时可见版本的回测。
#
# **术语**：
# - `Mkt-RF`：市场超额收益（市场收益减无风险利率）。
# - `HML`、`SMB`、`MOM`：多空因子组合（已经是超额收益）。
# - 缺失值：通过 `dropna()` 从所有计算中排除。

# %%
# 转换为 pandas 以便分析（提供器返回 Polars 数据）。
ff3_pd = ff3.to_pandas().set_index("timestamp")
mom_pd = mom.to_pandas().set_index("timestamp")
ff4_pd = ff4.to_pandas().set_index("timestamp")

# 合理性检查：验证数据采用小数单位（若提供器有缺陷则触发失败）。
for col in ["Mkt-RF", "HML", "SMB", "MOM"]:
    if col in ff4_pd.columns:
        median_abs = ff4_pd[col].dropna().abs().median()
        assert median_abs < 0.20, (
            f"{col}: median |r| = {median_abs:.2f} suggests percent units (provider bug)"
        )

print(
    f"Combined French panel: {len(ff4_pd):,} months, "
    f"{ff4_pd.index.min():%Y-%m} to {ff4_pd.index.max():%Y-%m}"
)

# %% [markdown]
# 教学 notebook 中值得保留单位合理性检查，因为因子数据集经常混用百分比和小数约定。单位错误若未被发现，会彻底扭曲后续每一个 Sharpe 比率和 t 统计量。

# %% [markdown]
# <a id="reference-data-nber-recessions"></a>
#
# ## 参考数据：NBER 经济衰退
#
# 来源：NBER 商业周期测定委员会（https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions）。静态列表包含 NBER 截至2020年经济收缩期认定的衰退。若要加入之后的经济收缩期，必须显式更新来源。

# %%
# NBER 衰退日期（从峰值到谷底）。
RECESSIONS = [
    ("1929-08-01", "1933-03-01"),  # 大萧条
    ("1937-05-01", "1938-06-01"),  # 1937年经济衰退
    ("1945-02-01", "1945-10-01"),  # 二战后衰退
    ("1948-11-01", "1949-10-01"),  # 1948年经济衰退
    ("1953-07-01", "1954-05-01"),  # 1953年经济衰退
    ("1957-08-01", "1958-04-01"),  # 1957年经济衰退
    ("1960-04-01", "1961-02-01"),  # 1960年经济衰退
    ("1969-12-01", "1970-11-01"),  # 1969年经济衰退
    ("1973-11-01", "1975-03-01"),  # 石油危机
    ("1980-01-01", "1980-07-01"),  # 1980年经济衰退
    ("1981-07-01", "1982-11-01"),  # 20世纪80年代初衰退
    ("1990-07-01", "1991-03-01"),  # 1990年经济衰退
    ("2001-03-01", "2001-11-01"),  # 互联网泡沫破裂
    ("2007-12-01", "2009-06-01"),  # 全球金融危机
    ("2020-02-01", "2020-04-01"),  # COVID-19 疫情
]

# 用于详细分析的主要危机时期。
CRISES = {
    "1987 Black Monday": ("1987-10-01", "1987-10-31"),
    "1998 LTCM": ("1998-08-01", "1998-10-31"),
    "2000-02 Dot-com": ("2000-03-01", "2002-10-31"),
    "2008-09 GFC": ("2007-10-01", "2009-03-31"),
    "2020 COVID": ("2020-02-01", "2020-03-31"),
    "2022 Inflation": ("2022-01-01", "2022-10-31"),
}

# %% [markdown]
# ---
#
# <a id="part-1-a-century-of-factor-performance"></a>
#
# # 第一部分：一个世纪的因子表现
#
# <a id="are-factor-premia-real"></a>
#
# ## 因子溢价是否真实存在？
#
# 对因子投资最有力的批评之一是：因子溢价是通过挖掘1963至1990年间的数据发现的。AQR 的 **Century of Factor Premia** 数据集提供了从1926年开始的历史序列，其中很大一部分早于这些因子的学术发表。
#
# > “价值和动量溢价存在于其被发现之前的数据中，这一事实提供了有说服力的发表前证据。”——Ilmanen et al.（2021）
#
# **重要区别**：这是“发现前”或“发表前”的证据，并非严格意义上工作流程中的“样本外”证据（后者要求在查看任何数据前预先登记）。由于这类证据较少受到事后选择窗口的影响，因此更有说服力。

# %% [markdown]
# 整个 notebook 使用统一的颜色分配，使每个因子在不同图表中保持一致。若一张图中同时显示超过五个因子，则突出其中一个，其余使用中性色，而非每个因子都使用单独颜色：读者无法记住八种颜色，迫使读者这样做的图表也不会有人认真解读。

# %%
factor_colors = {
    "Mkt-RF": COLORS["blue"],
    "HML": COLORS["copper"],
    "SMB": COLORS["neutral"],
    "MOM": COLORS["amber"],
    "Value": COLORS["copper"],
    "Momentum": COLORS["amber"],
    "Carry": COLORS["positive"],
    "Defensive": COLORS["slate"],
}

labels = {
    "Mkt-RF": "Market (Mkt-RF)",
    "HML": "Value (HML)",
    "SMB": "Size (SMB)",
    "MOM": "Momentum (MOM)",
    "RMW": "Profitability (RMW)",
    "CMA": "Investment (CMA)",
    "QMJ": "Quality (QMJ)",
    "BAB": "Low-Vol (BAB)",
    "TSMOM": "Trend (TSMOM)",
}

# %%
cum_returns = (1 + ff4_pd[["Mkt-RF", "HML", "SMB", "MOM"]]).cumprod()
terminal_growth = cum_returns.iloc[-1]

fig = go.Figure()

for col in ["Mkt-RF", "MOM", "HML", "SMB"]:
    fig.add_trace(
        go.Scatter(
            x=cum_returns.index,
            y=cum_returns[col],
            name=labels.get(col, col),
            line=dict(color=factor_colors[col], width=2),
            hovertemplate="%{x|%Y-%m}<br>%{y:.2f}x<extra></extra>",
        )
    )

# %% [markdown]
# <a id="add-recession-context"></a>
#
# ### 添加衰退背景
#
# 用衰退区间底色区分长期复利表现和危机时期表现。

# %%
# 添加衰退区间标记。
for start, end in RECESSIONS:
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    if start_dt >= cum_returns.index.min():
        fig.add_vrect(
            x0=start_dt,
            x1=end_dt,
            fillcolor=COLORS["silver_muted"],
            opacity=0.35,
            layer="below",
            line_width=0,
        )

wealth_tick_values = [0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1_000]
wealth_tick_text = [f"{value:g}x" for value in wealth_tick_values]
fig.update_layout(
    title=(
        f"Market and momentum dominate long-run factor wealth<br><sup>Growth of $1 in "
        f"published long-short factor returns, {cum_returns.index.min():%Y-%m} to "
        f"{cum_returns.index.max():%Y-%m}; log scale; shaded bands are NBER recessions</sup>"
    ),
    xaxis_title="Month",
    yaxis_title="Growth of $1 (log scale)",
    yaxis_type="log",
    yaxis=dict(tickmode="array", tickvals=wealth_tick_values, ticktext=wealth_tick_text),
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    hovermode="x unified",
    height=500,
)

show_plotly_with_alt(
    fig,
    "Four growth-of-one-dollar paths on a logarithmic axis from the 1920s to the present, for the market, momentum, value and size factors, with recessions shaded.",
)

# %% [markdown]
# <a id="what-the-wealth-paths-establish"></a>
#
# ### 财富路径能够说明什么
#
# 市场、价值、规模和动量序列都是已发表的多空研究组合。它们的全历史财富路径展示的是历史收益幅度，而非投资者能够实际实现的收益。后续的推断和时期比较部分将检验表面上的溢价是否具有统计显著性，以及 SMB 在1981年发表后是否走弱。
#
# > **重要**：这些是**多空因子组合收益**，并非可交易策略。上方的累计收益图展示的是理论财富路径，并假设：(1) 完美再平衡；(2) 交易成本为零；(3) 杠杆能力无限；(4) 空头头寸没有融资成本。因子策略的实际实施会产生显著滑点、融资成本和容量限制。应将这些数据用作已发表因子收益的证据，而非可直接投资的财富路径。

# %%
print("Growth of one dollar over the shared French history, gross of everything:")
for name, value in sorted(terminal_growth.items(), key=lambda item: -item[1]):
    print(f"  {name:<8} ${value:>12,.0f}")

# %% [markdown]
# 这些幅度体现了微小月度优势经长期复利后的结果，也说明若将长期因子图表解读为可实现收益，就会产生误导。这里没有扣除任何成本：空头端没有融资成本，没有换手成本，没有容量限制，也没有税费。该序列是纸面研究构造；它与可投资版本之间的差距，恰恰会随着部分因子赖以起效的换手增加而扩大。

# %% [markdown]
# <a id="century-of-factor-premia-pre-publication-evidence"></a>
#
# ## Century of Factor Premia：发表前的证据
#
# AQR 的“Century of Factor Premia”数据集提供了因子溢价的发现前证据。数据中的大部分年份（1926至1963年）早于因子的学术发表，因此较少受到事后选择窗口的影响。
#
# 注意：这里称为“发现前”比称为“样本外”更准确。真正的样本外检验要求在查看任何数据之前预先登记策略。

# %%
century_pd = century.to_pandas().set_index("timestamp")
century_columns = [
    "All asset classes Value",
    "All asset classes Momentum",
    "All asset classes Carry",
    "All asset classes Defensive",
]
assert set(century_columns) <= set(century_pd.columns)
century_factors = century_pd[century_columns].dropna()
cum_century = (1 + century_factors).cumprod()

print(
    f"Century panel: {len(century_factors):,} common months, "
    f"{century_factors.index.min():%Y-%m} to {century_factors.index.max():%Y-%m}"
)

# %% [markdown]
# 选取的四列是跨所有资产类别的汇总数据，将每个因子的股票选择和宏观资产类别子组合合并为一个序列。相比逐地区版本，使用汇总数据可将图中曲线从40条减少至4条，同时确保可比性：每条曲线都在相同市场集合上使用相同因子定义。

# %%
fig = go.Figure()

for col in cum_century.columns:
    short_name = col.removeprefix("All asset classes ")
    fig.add_trace(
        go.Scatter(
            x=cum_century.index,
            y=cum_century[col],
            name=short_name,
            line=dict(color=factor_colors[short_name], width=2),
            hovertemplate="%{x|%Y-%m}<br>%{y:.2f}x<extra></extra>",
        )
    )

fig.update_layout(
    title=(
        "Four aggregate premia persist across the Century sample"
        f"<br><sup>AQR published factor returns, {cum_century.index.min():%Y-%m} to "
        f"{cum_century.index.max():%Y-%m}; pre-publication history is not a "
        "preregistered holdout</sup>"
    ),
    xaxis_title="Month",
    yaxis_title="Growth of $1 (log scale)",
    yaxis_type="log",
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    height=500,
)
show_plotly_with_alt(
    fig,
    "Four growth-of-one-dollar paths on a logarithmic axis for the value, momentum, carry and defensive aggregates of the Century of Factor Premia data, each ending far above one, momentum highest, with value and carry roughly flat since about 2010.",
)

# %% [markdown]
# ---
#
# <a id="part-1-summary-what-a-premium-in-the-long-history-is-evidence-of"></a>
#
# ## 第一部分总结：长期历史中的溢价能够证明什么
#
# 价值、动量、套利和防御因子在可追溯到1926年的数据中都显示正溢价，其中大部分数据早于这些因子的发表。因此，这些发现更难被解释为事后挑选窗口的结果；这正是长期历史数据所回应的具体批评。
#
# 这些数据能够证明的是：毛收益中存在溢价。毛溢价与配置者最终获得的收益之间还有四个因素，而已发表研究序列均未衡量它们：持有组合的换手成本、空头端的融资成本、自身交易对价格造成影响的容量限制，以及再平衡时点和公司行动所产生的拖累。第16章对第一个因素建模，第18章衡量第三个因素。
#
# ---

# %% [markdown]
# ---
#
# <a id="part-2-statistical-rigor-do-factors-pass-significance-tests"></a>
#
# # 第二部分：统计严谨性——因子能否通过显著性检验？
#
# 传统显著性阈值假设只检验过一个假设。已发表的因子有数百个，而能发表出来的因子本身就是通过了某个门槛的，因此不应再用传统阈值来评判它们。
#
# Harvey、Liu 和 Zhu（2016）提出应提高该阈值，理由是：在大量候选项中搜索的研究领域，对单项发现应设置相应更高的门槛。他们的结论值得直接引用，因为措辞毫不含糊：
#
# > “金融经济学中声称的研究发现，大多数很可能是错误的。”
#
# 下面使用的更高阈值需要注意四点，以免误用于错误的统计量：
#
# 1. 它适用于**平均收益**的 t 统计量，而非 Sharpe 比率的显著性；两者是不同的统计量，分布也不同。
# 2. 它是针对横截面因子发现提出的建议，并非普遍适用的推断定律。
# 3. 合适的阈值取决于尝试了多少候选项。单个预先登记的检验，无需采用搜索数百个候选项时同样高的门槛。
# 4. 此处的 t 统计量使用 Newey-West 校正，因为月度因子收益存在自相关；不校正会低估标准误差。

# %% [markdown]
# <a id="the-t-statistic-the-threshold-applies-to"></a>
#
# ### 阈值所针对的 t 统计量
#
# 计算经过 Newey-West 校正的平均超额收益 t 统计量。该校正很重要：月度因子收益具有序列依赖，不校正标准误差会低估不确定性，从而使所有 t 统计量都朝同一方向被放大。


# %%
def calculate_mean_return_tstat(returns, periods_per_year=12):
    """计算 Harvey 检验使用的 Newey-West 平均收益 t 统计量。"""
    if hasattr(returns, "values"):
        returns = returns.values
    returns = returns[~np.isnan(returns)]

    n = len(returns)
    if n < 12:
        return {"mean_tstat": np.nan, "mean_return": np.nan, "nw_se_monthly": np.nan}

    mean_ret = np.mean(returns)

    # 选择 Newey-West 滞后阶数。
    max_lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    max_lag = max(1, min(max_lag, n // 4))

    # 计算 Newey-West HAC 方差。
    resid = returns - mean_ret
    gamma_0 = np.sum(resid**2) / n

    gamma_sum = 0
    for j in range(1, max_lag + 1):
        weight = 1 - j / (max_lag + 1)  # Bartlett 核
        gamma_j = np.sum(resid[j:] * resid[:-j]) / n
        gamma_sum += 2 * weight * gamma_j

    nw_var = (gamma_0 + gamma_sum) / n
    nw_se = np.sqrt(max(nw_var, 1e-10))

    mean_tstat = mean_ret / nw_se if nw_se > 0 else 0

    # 年化：mean_return 乘以 periods_per_year；nw_se 仍保留月频单位。
    # 推断使用 mean_tstat（根据月度数据计算），而非年化标准误差。
    return {
        "mean_tstat": mean_tstat,
        "mean_return": mean_ret * periods_per_year,
        "nw_se_monthly": nw_se,
    }


# %% [markdown]
# <a id="sharpe-ratio-uncertainty"></a>
#
# ### Sharpe 比率的不确定性
#
# Sharpe 比率的 t 统计量与 Harvey 阈值**不同**。下面的近似会先将月度估计值及其标准误差换算为年化单位，再根据收益自相关放大不确定性。这是一个清晰易懂的 Lo 式诊断，并非 Lo（2002）中的完整协方差表达式。


# %%
def compute_autocorrelation_adjustment(returns, max_lag: int) -> tuple[list[float], float]:
    autocorrs = []
    for k in range(1, max_lag + 1):
        if len(returns) > k + 1:
            rho_k = np.corrcoef(returns[:-k], returns[k:])[0, 1]
            autocorrs.append(np.clip(rho_k, -0.95, 0.95))
        else:
            autocorrs.append(0.0)

    lr_var_factor = 1.0
    for k, rho_k in enumerate(autocorrs, start=1):
        weight = 1 - k / (max_lag + 1)
        lr_var_factor += 2 * weight * rho_k
    return autocorrs, max(lr_var_factor, 0.1)


# %% [markdown]
# 在 Sharpe 函数中复用自相关校正，使 notebook 能明确展示统计假设，而不将其隐藏在一个大型代码单元中。


# %%
def calculate_sharpe_stats(returns, periods_per_year=12):
    """计算经过序列相关校正的年化 Sharpe 统计量。"""
    if hasattr(returns, "values"):
        returns = returns.values
    returns = returns[~np.isnan(returns)]

    n = len(returns)
    monthly_mean = np.mean(returns)
    monthly_std = np.std(returns, ddof=1)
    mean_ret = monthly_mean * periods_per_year
    std_ret = monthly_std * np.sqrt(periods_per_year)
    monthly_sharpe = monthly_mean / monthly_std if monthly_std > 0 else 0
    sharpe = monthly_sharpe * np.sqrt(periods_per_year)

    max_lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    max_lag = max(1, min(max_lag, n // 4))
    autocorrs, lr_var_factor = compute_autocorrelation_adjustment(returns, max_lag)
    se_monthly = np.sqrt((1 + 0.5 * monthly_sharpe**2) / n)
    se_sharpe = se_monthly * np.sqrt(lr_var_factor * periods_per_year)
    sharpe_tstat = sharpe / se_sharpe if se_sharpe > 0 else 0

    ci_lower = sharpe - 1.96 * se_sharpe
    ci_upper = sharpe + 1.96 * se_sharpe
    p_value = 2 * stats.norm.sf(abs(sharpe_tstat))
    mean_stats = calculate_mean_return_tstat(returns, periods_per_year)
    rho1 = autocorrs[0] if autocorrs else 0.0

    return {
        "sharpe": sharpe,
        "sharpe_tstat": sharpe_tstat,
        "t_stat": mean_stats["mean_tstat"],
        "p_value": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "ann_return": mean_ret,
        "ann_vol": std_ret,
        "n_months": n,
        "autocorr": rho1,
        "lr_var_factor": lr_var_factor,
        "sharpe_se": se_sharpe,
    }


# %% [markdown]
# <a id="maximum-drawdown"></a>
#
# ### 最大回撤
#
# 一个用于计算峰谷回撤的简单工具函数。


# %%
def calculate_max_drawdown(returns):
    """根据收益序列计算最大回撤。"""
    if hasattr(returns, "values"):
        returns = returns.values
    returns = returns[~np.isnan(returns)]
    cum_returns = np.cumprod(1 + returns)
    rolling_max = np.maximum.accumulate(cum_returns)
    drawdowns = cum_returns / rolling_max - 1
    return np.min(drawdowns)


# %% [markdown]
# <a id="compute-factor-statistics"></a>
#
# ### 计算因子统计量
#
# 对 Fama-French 和 AQR 提供的所有可用因子应用统计函数。

# %%
# 计算所有因子的统计量。
factor_stats = {}

# 推断时，各 French 因子使用其来源中全部可用历史。内连接后的 FF4 面板只适用于共享历史区间上的比较。
for col in ["Mkt-RF", "HML", "SMB"]:
    factor_stats[col] = calculate_sharpe_stats(ff3_pd[col].dropna())
factor_stats["MOM"] = calculate_sharpe_stats(mom_pd["MOM"].dropna())

# FF5 的附加因子（只转换一次，之后复用）。
ff5_pd = ff5.to_pandas().set_index("timestamp")
for col in ["RMW", "CMA"]:
    if col in ff5_pd.columns:
        factor_stats[col] = calculate_sharpe_stats(ff5_pd[col].dropna())

# AQR 因子。
if qmj is not None:
    qmj_pd = qmj.to_pandas().set_index("timestamp")
    if "USA" in qmj_pd.columns:
        factor_stats["QMJ"] = calculate_sharpe_stats(qmj_pd["USA"].dropna())
    elif "Global" in qmj_pd.columns:
        factor_stats["QMJ"] = calculate_sharpe_stats(qmj_pd["Global"].dropna())

if bab is not None:
    bab_pd = bab.to_pandas().set_index("timestamp")
    if "USA" in bab_pd.columns:
        factor_stats["BAB"] = calculate_sharpe_stats(bab_pd["USA"].dropna())
    elif "Global" in bab_pd.columns:
        factor_stats["BAB"] = calculate_sharpe_stats(bab_pd["Global"].dropna())

# %%
stats_df = pd.DataFrame(factor_stats).T
stats_df["significant_conventional"] = stats_df["t_stat"] > CONVENTIONAL_T_THRESHOLD
stats_df["significant_harvey"] = stats_df["t_stat"] > DISCOVERY_T_THRESHOLD
print(
    f"Clear the conventional bar of {CONVENTIONAL_T_THRESHOLD}: "
    f"{int(stats_df['significant_conventional'].sum())} of {len(stats_df)} factors"
)
print(
    f"Clear the Harvey bar of {DISCOVERY_T_THRESHOLD}:       "
    f"{int(stats_df['significant_harvey'].sum())} of {len(stats_df)} factors"
)
factor_order = ["Mkt-RF", "MOM", "HML", "RMW", "CMA", "QMJ", "BAB", "SMB"]
factor_order = [f for f in factor_order if f in factor_stats]

# %% [markdown]
# Harvey 阈值应应用于平均收益 t 统计量本身。超过3的柱通过保守的发现筛选；年化 Sharpe 则保留在悬停文本中，作为独立的经济量级诊断。

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=[labels.get(factor, factor) for factor in factor_order],
        y=[factor_stats[factor]["t_stat"] for factor in factor_order],
        marker_color=[
            COLORS["blue"]
            if factor_stats[factor]["t_stat"] > DISCOVERY_T_THRESHOLD
            else COLORS["neutral"]
            for factor in factor_order
        ],
        customdata=np.array([[factor_stats[factor]["sharpe"]] for factor in factor_order]),
        hovertemplate="<b>%{x}</b><br>Mean t (NW): %{y:.2f}<br>Annualized Sharpe: "
        "%{customdata[0]:.2f}<extra></extra>",
    )
)
fig.add_hline(y=DISCOVERY_T_THRESHOLD, line_dash="dash", line_color=COLORS["amber"], line_width=2)
fig.add_hline(
    y=CONVENTIONAL_T_THRESHOLD, line_dash="dot", line_color=COLORS["neutral"], line_width=2
)
fig.add_hline(y=0, line_color=COLORS["neutral"], line_width=1)

fig.update_layout(
    title=(
        "Two thresholds, and the factors that fall between them"
        f"<br><sup>Newey-West t-statistics on mean monthly returns. Dotted line: the conventional "
        f"threshold of {CONVENTIONAL_T_THRESHOLD:.0f}. Dashed line: Harvey's discovery threshold "
        f"of {DISCOVERY_T_THRESHOLD:.0f}. Bars between them clear the first and not the second. "
        "Histories differ by factor.</sup>"
    ),
    xaxis_title="Published factor portfolio",
    yaxis_title="Mean-return t-statistic (Newey-West)",
    showlegend=False,
    height=450,
)

show_plotly_with_alt(
    fig,
    "Bars of the Newey-West t-statistic on each factor's mean monthly return, with a dotted line at the conventional threshold of two and a dashed line at the discovery threshold of three; bars clearing the higher line are coloured.",
)

# %% [markdown]
# <a id="test-the-smb-decay-claim-directly"></a>
#
# ### 直接检验 SMB 衰减的说法
#
# 全样本 SMB 统计量无法证明发表后发生了衰减。按发表年份1981年进行切分，可以直观展示两段时期的差异，同时明确将其作为事后描述性比较。

# %%
smb_returns = ff3_pd["SMB"].dropna()
smb_periods = {
    "Pre-1981": smb_returns[smb_returns.index < "1981-01-01"],
    "1981-present": smb_returns[smb_returns.index >= "1981-01-01"],
}
smb_period_stats = {name: calculate_sharpe_stats(values) for name, values in smb_periods.items()}

fig = go.Figure(
    go.Bar(
        x=list(smb_period_stats),
        y=[stats["ann_return"] * 100 for stats in smb_period_stats.values()],
        marker_color=[COLORS["blue"], COLORS["neutral"]],
        text=[f"t = {stats['t_stat']:.2f}" for stats in smb_period_stats.values()],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Annualized mean: %{y:.2f}%<br>%{text}<extra></extra>",
    )
)
fig.add_hline(y=0, line_color=COLORS["neutral"], line_width=1)
fig.update_layout(
    title=(
        "The size premium's two halves differ across its publication year"
        "<br><sup>Annualized mean monthly return; labels show Newey-West t-statistics; "
        "ex-post period split</sup>"
    ),
    xaxis_title="Sample period",
    yaxis_title="Annualized mean return (%)",
    height=420,
)
show_plotly_with_alt(
    fig,
    "Two bars of annualized mean return for the size factor, before and from 1981, each labelled with its Newey-West t-statistic.",
)

# %%
for period, period_stats in smb_period_stats.items():
    print(
        f"{period:<14} annualized mean {period_stats['ann_return']:>7.1%}   "
        f"t-statistic {period_stats['t_stat']:>5.2f}"
    )

# %% [markdown]
# 划分日期就是该因子的发表年份，是在已经知道后续情况的前提下选定的。因此，这只是对历史前后两段的描述，并非检验；至少有三种同样说得通的解释：溢价可能在为人所知后被套利消除；四十年间市场可能因其他原因发生变化；或者前半段的估计值只是偏高，后半段才反映真实水平，那么所谓衰减只是划分线位置造成的假象。
#
# 要区分这些解释，需要本次划分所不具备的证据：即事先有理由认为变化应当发生在这个日期，而不是其他日期。

# %% [markdown]
# ---
#
# <a id="part-3-value-and-momentum-everywhere"></a>
#
# # 第三部分：各类市场中的价值与动量
#
# Asness、Moskowitz 和 Pedersen（2013）发现，价值和动量溢价不仅存在于美国股票市场，还遍布**全球8种不同资产类别**。这一结果削弱了仅针对美国股票因子研究所提出的单一市场数据挖掘批评。
#
# > “我们在八个不同的市场和资产类别中发现一致的价值与动量收益溢价。”——Asness, Moskowitz & Pedersen（2013）

# %%
vme_pd = vme.to_pandas().set_index("timestamp")
print(f"Value-and-momentum panel: {len(vme_pd):,} months, {len(vme_pd.columns)} series")

# %% [markdown]
# 将 AQR VME 列后缀（`VALLS_VME_XX90`、`MOMLS_VME_XX90`）映射为显示标签。`EQ`、`FX`、`FI`、`COM` 表示跨资产类别；`US90`、`UK90`、`ROE90`、`JP90` 表示地区股票板块。

# %%
asset_class_map = {
    "US90": "US Equities",
    "UK90": "UK Equities",
    "ROE90": "Europe ex-UK",
    "JP90": "Japan",
    "EQ": "All Equities",
    "FX": "Currencies",
    "FI": "Fixed Income",
    "COM": "Commodities",
}
vme_stats = []

# %% [markdown]
# 价值/动量汇总行（“所有市场”曲线）使用合并后的 `VAL` / `MOM` 列，而非任一单独资产类别。

# %%
if "VAL" in vme_pd.columns and "MOM" in vme_pd.columns:
    val_data = vme_pd["VAL"].dropna()
    mom_data = vme_pd["MOM"].dropna()
    if len(val_data) > 12 and len(mom_data) > 12:
        common_idx = val_data.index.intersection(mom_data.index)
        val_stats = calculate_sharpe_stats(val_data.loc[common_idx])
        mom_stats = calculate_sharpe_stats(mom_data.loc[common_idx])
        corr = val_data.loc[common_idx].corr(mom_data.loc[common_idx])
        vme_stats.append(
            {
                "Asset Class": "EVERYWHERE",
                "Value SR": val_stats["sharpe"],
                "Value t": val_stats["t_stat"],
                "Momentum SR": mom_stats["sharpe"],
                "Momentum t": mom_stats["t_stat"],
                "Val-Mom Corr": corr,
                "Common Months": len(common_idx),
            }
        )

# %%
# 然后按资产类别添加结果。
for suffix, display_name in asset_class_map.items():
    val_col = f"VALLS_VME_{suffix}"
    mom_col = f"MOMLS_VME_{suffix}"
    assert val_col in vme_pd.columns and mom_col in vme_pd.columns
    val_data = vme_pd[val_col].dropna()
    mom_data = vme_pd[mom_col].dropna()
    common_idx = val_data.index.intersection(mom_data.index)
    assert len(common_idx) > 12
    val_stats = calculate_sharpe_stats(val_data.loc[common_idx])
    mom_stats = calculate_sharpe_stats(mom_data.loc[common_idx])
    vme_stats.append(
        {
            "Asset Class": display_name,
            "Value SR": val_stats["sharpe"],
            "Value t": val_stats["t_stat"],
            "Momentum SR": mom_stats["sharpe"],
            "Momentum t": mom_stats["t_stat"],
            "Val-Mom Corr": val_data.loc[common_idx].corr(mom_data.loc[common_idx]),
            "Common Months": len(common_idx),
        }
    )

# %%
assert len(vme_stats) == 9
vme_df = pd.DataFrame(vme_stats)
class_corr = vme_df.loc[vme_df["Asset Class"] != "EVERYWHERE", "Val-Mom Corr"]
median_vme_corr = float(class_corr.median())
min_vme_corr = float(class_corr.min())
max_vme_corr = float(class_corr.max())

# %% [markdown]
# 跨资产比较比任何单一地区都更有意义。下图将经济量级（Sharpe）与分散化指标（相关性）分开展示。

# %% [markdown]
# 双面板图：左侧为各资产类别的 Sharpe 比率，右侧为价值与动量的相关性。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Annualized Sharpe", "Value-Momentum Correlation"),
)

# %% [markdown]
# 左侧面板——价值和动量 Sharpe 比率并列的条形图。

# %%
_ = fig.add_trace(
    go.Bar(
        x=vme_df["Asset Class"],
        y=vme_df["Value SR"],
        name="Value",
        marker_color=factor_colors["Value"],
    ),
    row=1,
    col=1,
)
_ = fig.add_trace(
    go.Bar(
        x=vme_df["Asset Class"],
        y=vme_df["Momentum SR"],
        name="Momentum",
        marker_color=factor_colors["Momentum"],
    ),
    row=1,
    col=1,
)

# %% [markdown]
# 右侧面板——价值与动量相关性，负相关（有助于分散风险）为蓝色，正相关为红色。

# %%
_ = fig.add_trace(
    go.Bar(
        x=vme_df["Asset Class"],
        y=vme_df["Val-Mom Corr"],
        name="Correlation",
        marker_color=[
            COLORS["negative"] if value > 0 else COLORS["blue"] for value in vme_df["Val-Mom Corr"]
        ],
        showlegend=False,
    ),
    row=1,
    col=2,
)

# %%
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=2)
fig.update_layout(
    title=(
        "Value and momentum are negatively correlated in every asset class"
        "<br><sup>Monthly published long-short returns, before any implementation cost</sup>"
    ),
    barmode="group",
    height=480,
    legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.45),
)
fig.update_xaxes(title_text="Asset class", tickangle=-30)
fig.update_yaxes(title_text="Annualized Sharpe ratio", row=1, col=1)
_ = fig.update_yaxes(title_text="Correlation", range=[-1, 1], row=1, col=2)

# %%
show_plotly_with_alt(
    fig,
    "Two panels by asset class: annualized Sharpe ratios for value and momentum side by side on the left, and their correlation on the right, every bar on the right below zero.",
)

# %%
everywhere_corr = float(vme_df.loc[vme_df["Asset Class"] == "EVERYWHERE", "Val-Mom Corr"].iloc[0])
print("Value-momentum correlation across the sleeves:")
print(f"  lowest  {min_vme_corr:+.2f}")
print(f"  median  {median_vme_corr:+.2f}")
print(f"  highest {max_vme_corr:+.2f}")
print(f"  pooled across everything: {everywhere_corr:+.2f}")

# %% [markdown]
# <a id="the-diversification-benefit"></a>
#
# ### 分散化收益
#
# 一个关键发现是，图中每个 VME 细分类别中，**价值与动量都呈负相关**。这带来了分散化潜力，但已发表的多空收益并未计入投资者的实施成本或约束。
#
# 负相关背后的机制是，这两种策略的构造决定了它们买入的资产几乎相反。价值策略买入近期下跌、基本面比率显示便宜的资产；动量策略买入近期上涨的资产。某项资产刚刚下跌时，同一信息会使其进入价值组合、同时退出动量组合；因此一方获得回报时，另一方通常不会。
#
# 这是结构性解释，而非纯粹的经验结论，因此其价值超过相关性估计值本身。单一样本中测得的负相关可能只是抽样噪声；若负相关有其结构性原因，则更可能持续存在。

# %% [markdown]
# ---
#
# <a id="part-4-factor-correlations-and-diversification"></a>
#
# # 第四部分：因子相关性与分散化

# %% [markdown]
# 计算相关性要求所有序列在相同月份均有数据，因此下方面板只使用所有序列都覆盖的共同窗口。这个窗口由最短序列决定，会舍弃最长序列数十年的历史——这是实实在在的代价；另一种做法是使用基于不同样本期计算的相关矩阵，但矩阵中的数值彼此无法比较。

# %%
combined_pl = ff6.select(["timestamp", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]).with_columns(
    pl.col("timestamp").cast(pl.Datetime("us"))
)

# 将 AQR 因子加入共同时间段的数据面板。
if qmj is not None and "USA" in qmj.columns:
    qmj_usa = qmj.select([pl.col("timestamp"), pl.col("USA").alias("QMJ")]).with_columns(
        pl.col("timestamp").cast(pl.Datetime("us"))
    )
    combined_pl = combined_pl.join(qmj_usa, on="timestamp", how="full", coalesce=True)

if bab is not None and "USA" in bab.columns:
    bab_usa = bab.select([pl.col("timestamp"), pl.col("USA").alias("BAB")]).with_columns(
        pl.col("timestamp").cast(pl.Datetime("us"))
    )
    combined_pl = combined_pl.join(bab_usa, on="timestamp", how="full", coalesce=True)

# 筛选共同时间段（1972年至今）并删除空值。
combined_pl = combined_pl.filter(pl.col("timestamp") >= pl.date(1972, 1, 1)).drop_nulls()

print(
    f"Common eight-factor panel: {len(combined_pl):,} months, "
    f"{combined_pl['timestamp'].min():%Y-%m} to {combined_pl['timestamp'].max():%Y-%m}"
)

# 仅在计算相关性和绘图时转换为 pandas 格式。
combined_data = combined_pl.to_pandas().set_index("timestamp")

# %%
# 计算共同时间段内的因子相关矩阵。
corr_matrix = combined_data.corr()

# 创建显示标签。
corr_labels = {col: labels.get(col, col) for col in corr_matrix.columns}
corr_display = corr_matrix.copy()
corr_display.index = [corr_labels.get(c, c) for c in corr_display.index]
corr_display.columns = [corr_labels.get(c, c) for c in corr_display.columns]

# %% [markdown]
# 遮盖重复信息的上三角，并使用以零为中心的固定发散色阶。

# %%
corr_plot = corr_display.mask(np.triu(np.ones(corr_display.shape, dtype=bool), k=1))
corr_text = corr_plot.apply(
    lambda column: column.map(lambda value: "" if pd.isna(value) else f"{value:.2f}")
)
fig = go.Figure(
    go.Heatmap(
        z=corr_plot.to_numpy(),
        x=corr_plot.columns,
        y=corr_plot.index,
        text=corr_text.to_numpy(),
        texttemplate="%{text}",
        colorscale=ml4t_diverging(),
        zmin=-1,
        zmax=1,
        zmid=0,
        colorbar=dict(title="Correlation"),
        hovertemplate="%{y} vs %{x}<br>Correlation: %{z:.2f}<extra></extra>",
    )
)

# %% [markdown]
# 添加信息优先的标题和明确的图表尺寸。

# %%
_ = fig.update_layout(
    title=(
        "Pairwise correlations among the factors, over their shared history"
        "<br><sup>Pairwise correlations over the window in which all factors have history</sup>"
    ),
    height=560,
    margin=dict(l=135, r=90, b=120),
    xaxis_title="Factor",
    yaxis_title="Factor",
)

show_plotly_with_alt(
    fig,
    "Lower-triangle correlation heatmap of eight factors over their shared window, each cell labelled, on a diverging scale centred at zero.",
)

# %%
print(
    "Value against momentum, US equity factors over the shared window: "
    f"{corr_matrix.loc['HML', 'MOM']:+.2f}"
)
print(f"The same pair pooled across all VME asset classes: {everywhere_corr:+.2f}")

# %% [markdown]
# <a id="key-correlation-insights"></a>
#
# ### 相关性的关键启示
#
# 1. **价值与动量**：热力图上方打印的两行数据将美国股票市场估计值与跨资产估计值并列展示。两者均为负值但数值不同，这正是跨资产证据带来的信息：某种关系若只在一个市场成立，可能是该市场特有的；若在八种市场中都成立，就更难以此解释。
#
# 2. **质量（QMJ）和低波动率（BAB）相对于市场的关系**：有三种容易混为一谈、但并不相同的性质。*多空*只表示组合同时持有多头和空头。*美元中性*表示两个腿的名义金额相等。*Beta 中性*表示两条腿的市场敞口相互抵消；若两腿的 beta 不同，即使美元金额相等，也不会实现这一点。BAB 的设计目标是第三种：将低 beta 腿加杠杆至 beta 为1，并降低高 beta 腿的杠杆至 beta 为1，再将两腿相互对冲，因此其*估计*净 beta 按构造为零。但实际敞口仍可能不同，因为 beta 是根据过去收益估计的，会随时间变化。下三角中的相关性表示各因子在此窗口内与市场共同变动的程度。相关性不是 beta——它还受两个序列波动率缩放——因此这些单元格只能说明共同变动关系；要衡量敞口，应像 `01_portfolio_metrics` 中那样对收益序列进行回归。

# %% [markdown]
# ---
#
# <a id="part-5-crisis-performance-who-provides-crisis-alpha"></a>
#
# # 第五部分：危机时期的表现——谁能提供“危机 Alpha”？
#
# 当组合其他部分亏损时仍能带来收益的因子，比只在平稳市场中赚取相同溢价的因子对配置者更有价值，因为它可以帮助投资者在整个危机期间继续持有组合。**危机 Alpha** 指的是股票市场回撤期间取得的正收益。
#
# 这些窗口是事后选择的。它们描述历史共同变动关系，不能证明某个因子能够对冲未来危机。

# %%
# 计算危机时期的收益。
crisis_factors = ["Mkt-RF", "HML", "SMB", "MOM"]
if "QMJ" in combined_data.columns:
    crisis_factors.append("QMJ")
if "BAB" in combined_data.columns:
    crisis_factors.append("BAB")

crisis_returns = {}
for crisis_name, (start, end) in CRISES.items():
    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)

    mask = (combined_data.index >= start_dt) & (combined_data.index <= end_dt)
    crisis_data = combined_data[mask]

    if len(crisis_data) > 0:
        crisis_returns[crisis_name] = {}
        for col in crisis_factors:
            if col in crisis_data.columns:
                data = crisis_data[col].dropna()
                if len(data) > 0:
                    cum_ret = (1 + data).prod() - 1
                    crisis_returns[crisis_name][col] = cum_ret

crisis_df = pd.DataFrame(crisis_returns).T

# %%
tsmom_pd = tsmom.to_pandas().set_index("timestamp")
assert "TSMOM" in tsmom_pd.columns
for crisis_name, (start, end) in CRISES.items():
    tsmom_crisis = tsmom_pd.loc[pd.to_datetime(start) : pd.to_datetime(end), "TSMOM"].dropna()
    if len(tsmom_crisis) > 0:
        crisis_df.loc[crisis_name, "TSMOM"] = (1 + tsmom_crisis).prod() - 1

# %% [markdown]
# 使用带正负号的收益热力图，可以清晰呈现危机模式，而无需为七个类别分别指定颜色。空白单元格表示该因子的历史数据尚未开始。

# %%
available_factors = [
    f for f in ["Mkt-RF", "MOM", "HML", "QMJ", "BAB", "TSMOM", "SMB"] if f in crisis_df.columns
]
crisis_plot = crisis_df[available_factors].rename(columns=labels) * 100
tsmom_positive = int((crisis_df["TSMOM"].dropna() > 0).sum())
tsmom_observed = int(crisis_df["TSMOM"].notna().sum())

fig = go.Figure(
    go.Heatmap(
        z=crisis_plot.to_numpy(),
        x=crisis_plot.columns,
        y=crisis_plot.index,
        text=np.round(crisis_plot.to_numpy(), 1),
        texttemplate="%{text:.1f}%",
        colorscale=ml4t_diverging(),
        zmid=0,
        colorbar=dict(title="Return (%)"),
        hovertemplate="%{y}<br>%{x}: %{z:.1f}%<extra></extra>",
    )
)

# %%
fig.update_layout(
    title=(
        "Trend following was positive in most of these chosen windows"
        "<br><sup>Cumulative monthly returns over windows chosen after the fact; blanks predate "
        "a factor's history</sup>"
    ),
    xaxis_title="Published factor portfolio",
    yaxis_title="Selected crisis window",
    height=520,
    margin=dict(l=105, r=75, b=100),
)
show_plotly_with_alt(
    fig,
    "Heatmap of cumulative factor return, one row per named crisis window and one column per factor, red for losses and blue for gains, with blank cells where a factor's history had not begun.",
)

# %% [markdown]
# **解读**：危机时期的表现最能体现相关性和溢价的经济意义。某个因子平均来看复合收益不错，但在组合其他部分承压时恰好失效，那么它在配置中的价值就会大打折扣。

# %% [markdown]
# <a id="crisis-performance-observations"></a>
#
# ### 危机时期的表现观察
#
# 1. **市场（Mkt-RF）**：根据定义，在危机期间收益大幅为负。
#
# 2. **动量（MOM）**：结果不一。有些事件中提供了危机 Alpha，但在2009年趋势剧烈反转时遭遇了著名的“动量崩盘”。
#
# 3. **价值（HML）**：危机期间通常为负，因为便宜的股票可能变得更便宜。2020年 COVID 崩盘对价值策略尤其不利。
#
# 4. **质量（QMJ）**：各次危机中的观测收益不同；热力图展示了历史上“转向优质资产”的描述在哪些时期适用、在哪些时期不适用。
#
# 5. **趋势（TSMOM）**：已发表的汇总序列在大多数观测窗口中为正，但并非全部如此。该数据从1985年开始，因此无法衡量更早的危机。

# %% [markdown]
# ---
#
# <a id="part-6-risk-and-return-in-one-view"></a>
#
# # 第六部分：一图呈现风险与收益

# %% [markdown]
# <a id="summary-helper"></a>
#
# ### 汇总辅助函数
#
# 最后一张图以统一的数值行结构呈现 French 和 AQR 数据源。


# %%
def append_summary_row(
    summary_stats: list[dict[str, object]],
    factor: str,
    source: str,
    returns: pd.Series,
    stats_dict: dict[str, float],
) -> None:
    """为一个因子序列添加一行数值汇总。"""
    summary_stats.append(
        {
            "Factor": labels.get(factor, factor),
            "Source": source,
            "Period": f"{returns.index.min():%Y}-{returns.index.max():%Y}",
            "Ann. Return": stats_dict["ann_return"],
            "Ann. Volatility": stats_dict["ann_vol"],
            "Sharpe Ratio": stats_dict["sharpe"],
            "t-statistic": stats_dict["t_stat"],
            "Max Drawdown": calculate_max_drawdown(returns),
            "Skewness": returns.skew(),
            "Months": len(returns),
        }
    )


# %%
# 构建完整汇总表。
summary_stats = []

# Fama-French 因子。
for factor in ["Mkt-RF", "HML", "SMB", "MOM"]:
    if factor in factor_stats:
        source_data = mom_pd if factor == "MOM" else ff3_pd
        returns = source_data[factor].dropna()
        s = factor_stats[factor]

        append_summary_row(summary_stats, factor, "French", returns, s)

# FF5 附加因子（ff5_pd 已在上文转换）。
for factor in ["RMW", "CMA"]:
    if factor in factor_stats:
        returns = ff5_pd[factor].dropna()
        s = factor_stats[factor]

        append_summary_row(summary_stats, factor, "French", returns, s)

# AQR 因子。
for factor, data in [("QMJ", qmj), ("BAB", bab)]:
    if data is not None and factor in factor_stats:
        data_pd = data.to_pandas().set_index("timestamp")
        col = "USA" if "USA" in data_pd.columns else data_pd.columns[0]
        returns = data_pd[col].dropna()
        s = factor_stats[factor]

        append_summary_row(summary_stats, factor, "AQR", returns, s)

summary_df = pd.DataFrame(summary_stats).set_index("Factor")
label_positions = {
    "Market (Mkt-RF)": "middle left",
    "Momentum (MOM)": "top center",
    "Value (HML)": "top center",
    "Size (SMB)": "bottom center",
    "Profitability (RMW)": "top right",
    "Investment (CMA)": "bottom right",
    "Quality (QMJ)": "top right",
    "Low-Vol (BAB)": "top center",
}

# %% [markdown]
# 带标签的风险收益图取代了冗长重复的汇总结果。由于各因子历史数据的起始日期不同，图中比较仍然是历史性的、描述性的。

# %%
fig = go.Figure(
    go.Scatter(
        x=summary_df["Ann. Volatility"] * 100,
        y=summary_df["Ann. Return"] * 100,
        mode="markers+text",
        text=summary_df.index,
        textposition=[label_positions[label] for label in summary_df.index],
        marker=dict(
            size=12,
            color=[
                COLORS["blue"] if value > DISCOVERY_T_THRESHOLD else COLORS["neutral"]
                for value in summary_df["t-statistic"]
            ],
        ),
        customdata=summary_df[["Sharpe Ratio", "t-statistic", "Max Drawdown", "Period"]],
        hovertemplate=(
            "<b>%{text}</b><br>Annualized return: %{y:.1f}%<br>Annualized volatility: "
            "%{x:.1f}%<br>Sharpe: %{customdata[0]:.2f}<br>Mean t (NW): "
            "%{customdata[1]:.2f}<br>Max drawdown: %{customdata[2]:.1%}<br>Period: "
            "%{customdata[3]}<extra></extra>"
        ),
    )
)
fig.update_layout(
    title=(
        "Annualized return against volatility for eight published factors"
        "<br><sup>Published monthly factor returns; blue markers clear the discovery "
        "threshold; "
        "sample histories differ</sup>"
    ),
    xaxis_title="Annualized volatility (%)",
    yaxis_title="Annualized mean return (%)",
    height=500,
    margin=dict(l=75, r=75, b=80),
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Scatter of eight factors, annualized volatility against annualized mean return, each point labelled, coloured by whether its t-statistic clears the discovery threshold.",
)

# %%
print(f"Median value-momentum correlation across asset classes: {median_vme_corr:+.2f}")
print(
    f"Factor means clearing the discovery threshold: "
    f"{int(stats_df['significant_harvey'].sum())} of {len(stats_df)}"
)
print(f"Crisis windows in which trend following was positive: {tsmom_positive} of {tsmom_observed}")

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行的结果
#
# 上图上方打印了三个计数。第一个表示在经过自相关调整的月平均收益 t 统计量上，有多少个已测因子超过传统阈值2；第二个表示有多少因子超过 Harvey 提出的发现阈值3；两者之差体现了对此集合提高多重检验门槛所付出的代价。第三个计数表示在人工挑选的危机窗口中，趋势跟随收益为正的窗口数量。
#
# 这三个计数都不是对未来结果的检验。每个序列都是已经发表的研究组合，本身就是因为通过了某个门槛才被选入文献；而危机窗口也正是因为它们属于危机时期才被选出。

# %% [markdown]
# ---
#
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **因子之间若因结构性原因而负相关，其价值高于各自 Sharpe 都很高但彼此没有这种关系的两个因子。** 价值策略买入近期下跌的资产，动量策略买入近期上涨的资产，因此同一条信息会使某项资产进入一个组合、退出另一个组合。这是一种机制，而非单纯的相关性估计；它让我们有理由预期这种关系在测量样本之外仍然成立。
# 2. **相信一个已发表因子所需的门槛，高于发表它所需的门槛。** 已测试数百个候选项，能留下来的都是通过某个门槛的，因此再用原来筛选它们的门槛评判它们会构成循环论证。将门槛提高到 Harvey 的发现阈值，正是对此问题的检验；而该阈值淘汰的因子数量少于整个文献范围，这符合预期，因为本集合包括领域内得到最多复现的因子，而不是从所有已发表因子中随机抽取的样本。
# 3. **历史更长不等于证据更强。** 本文所有序列都是当前版本的已发表研究数据，提供器可能对其进行修订、回填；而且其中没有一项扣除了融资、换手或真实配置会面临的容量限制。
# 4. **事后挑选的危机窗口无法检验保险效果。** 趋势跟随在图示的大多数窗口中为正，但这些窗口是因为属于危机时期才被选出来的。这一点值得了解，但不能据此预测下一次危机中的表现。
# 5. **因子发表后走弱是需要记录的衰减现象，而不能直接断言其原因。** 按本次划分，规模溢价在发表后较弱。究竟是发表导致溢价消失、市场发生了变化，还是最初估计值因运气而偏高，这份证据无法区分这三种解释。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 所有序列都是已发表的多空研究组合，未扣除实施成本。在配置者获得这些收益之前，融资、卖空成本、换手和容量等因素都会侵蚀收益；本文未衡量这些因素。
# - 各因子的历史长度不同，因此比较全部因子时，要么受限于最短窗口，要么所比较的统计量来自不同样本。本文两种做法都有，并会在图表中注明采用了哪一种。
# - 危机窗口以及发表前后的划分日期都是在知晓结果后选择的。它们用于描述，而非检验。
#
# **下一步：** [`06_hierarchical_risk_parity`](06_hierarchical_risk_parity.ipynb) 将构建一种把上方相关结构作为树来读取、而非进行矩阵求逆的配置器。第17.4节讨论基线配置器和因子分散化。
#
# <a id="references"></a>
#
# ## 参考文献
#
# - Asness, Moskowitz & Pedersen (2013), "Value and Momentum Everywhere"
# - Harvey, Liu & Zhu (2016), "...and the Cross-Section of Expected Returns"
# - Ilmanen et al. (2021), "How Do Factor Premia Vary Over Time?"
# - Moskowitz, Ooi & Pedersen (2012), "Time Series Momentum"
# - Lo (2002), "The Statistics of Sharpe Ratios"
#
# 完整书目以及 Data Library / AQR 许可说明见本章正文。
