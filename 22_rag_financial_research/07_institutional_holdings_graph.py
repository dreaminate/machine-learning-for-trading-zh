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
# <a id="institutional-holdings-graph-point-in-time-13f-features"></a>
#
# # 机构持仓图：点时 13F 特征
#
# **Docker image**: `ml4t`
#
# **第 22 章：金融研究中的 RAG**（第 22.8 节）
#
# 本 Notebook 根据 13F 持仓构建机构—股票二部图，并推导共同持仓相似度、拥挤度和
# 机构持仓变化描述指标，供下游研究使用。
#
# **学习目标**：
# - 构建归一化的机构—股票持仓矩阵，并据此计算股票之间的余弦相似度。
# - 构造横截面的持仓广度和持仓变化特征。
# - 根据机构之间的相似度识别投资组合重叠和策略集群。
# - 检查下游 GNN 流程使用的股票级特征（规范下载器负责生成，第 23 章负责使用）。
#
# **书中对应内容**：第 22 章第 22.8 节（应用）
#
# **前置条件**：原始 13F 持仓由规范下载器 `data/equities/positioning/13f_download.py`
# 生成；运行本 Notebook 前请先运行一次该脚本（或参阅
# `data/equities/fundamentals/README.md`）。下载流程（SEC EDGAR 提交 API、XML 信息表）
# 见第 4 章 Notebook 05。
#
# <a id="what-13f-data-exposes"></a>
#
# ## 13F 数据能提供哪些信息
#
# - **延迟披露**：报告季度的持仓仅在向 SEC 申报的日期之后才可观测。
# - **管理机构层面的持仓**：报告机构的季度末股票多头持仓，可与价格数据关联，供
#   下游特征研究使用。
# - **拥挤度描述指标**：广度和集中度概括披露持仓的分布情况；本例不测量清算压力。
# - **共同持仓结构**：被同一机构持有的股票组成二部图，可用于相似度和聚类分析。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 这些参数设置机构范围和申报时间区间。原始数据已存储在磁盘上；本 Notebook 通过
# 规范加载器读取，再缩小数据范围。

# %%
"""机构持仓图：点时 13F 持仓描述指标。"""

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from polars.testing import assert_frame_equal

from data import load_13f_edges, load_13f_stock_features, load_institutional_holdings_13f
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 机构范围由一组 CIK 构成，显示名称来自申报文件，而非本文件。CIK 才是机构标识；若
# 手写名称与申报方不一致，下游所有表格都会将该管理机构改名。本 Notebook 曾有一个
# 此类错误：0001450144 被写作 “Two Sigma Investments”，但该 CIK 实际申报方为
# TWO SIGMA SECURITIES, LLC（做市实体），与 Two Sigma Investments LP 的投资组合
# 不同。
#
# 扩展该列表可扩大分析范围；数据文件中其他 CIK 对应的行都会被丢弃。

# %% tags=["parameters"]
NUM_QUARTERS = 4
MAX_INSTITUTIONS = 0

SELECTED_CIKS = [
    "0001067983",
    "0001350694",
    "0001037389",
    "0001450144",
    "0001009207",
    "0001167557",
    "0001423053",
    "0001273087",
    "0001603466",
    "0001167483",
]

# %%
if MAX_INSTITUTIONS > 0:
    SELECTED_CIKS = SELECTED_CIKS[:MAX_INSTITUTIONS]

print(f"Institution filter: {len(SELECTED_CIKS)}")
print(f"Quarters to retain: {NUM_QUARTERS}")

# %% [markdown]
# <a id="part-1-load-holdings-data"></a>
#
# ## 第 1 部分：加载持仓数据
#
# `data/equities/positioning/13f_download.py` 从 SEC EDGAR 获取 13F-HR 申报文件，
# 解析每份信息表，并在 `$ML4T_DATA_PATH/equities/positioning/13f/` 写出一个
# `institutional_holdings.parquet` 数据文件。本节直接读取该文件，并筛选出关注的
# 机构和季度。
#
# 如果文件缺失，加载器会抛出 `DataNotFoundError`，并提示下载器和对应 README 的位置。
#
# 机构数量和季度区间决定图的密度，下方的所有描述指标都会受到其影响。仅含十家
# 管理机构的范围较小；第 3 部分会展示这如何影响基于该范围计算的相似度。

# %%
holdings_df = load_institutional_holdings_13f()
required_provenance = {"report_date", "put_call"}
missing_provenance = required_provenance - set(holdings_df.columns)
if missing_provenance:
    raise ValueError(
        "The canonical 13F artifact lacks required SEC provenance: "
        f"{sorted(missing_provenance)}. Regenerate it with the canonical downloader."
    )
if holdings_df.schema["report_date"] != pl.Date:
    raise TypeError("Canonical 13F report_date must use the Polars Date type.")


# %% [markdown]
# 管理机构是否提交了某个季度的申报，以及该季度何时公开，关系到什么内容已被*披露*，
# 而非哪些内容会进入图。数据生成器将任意已披露记录均视为机构已申报的证据，因此这
# 两项都应从下方期权筛选之前选出的持仓中计算：即使管理机构只披露了期权，也算已申报。
# 若根据筛选后的数据框判断覆盖范围，本 Notebook 可能会错误拒绝数据生成器已采用的
# 季度，最终的同等性断言也会比较两个不同季度。

# %%
holdings_df = holdings_df.filter(pl.col("cik").is_in(SELECTED_CIKS))
disclosed_df = holdings_df
option_rows = holdings_df.filter(
    pl.col("put_call").fill_null("").cast(pl.Utf8).str.strip_chars() != ""
).height
holdings_df = holdings_df.filter(
    pl.col("put_call").fill_null("").cast(pl.Utf8).str.strip_chars() == ""
)
print(f"Excluded {option_rows:,} put/call rows; retained long-equity rows only.")

if holdings_df["filing_date"].min().isoformat() < "2023-01-03":
    raise ValueError("Pre-2023 13F values require a thousands-to-dollars conversion.")

# 数据生成器仍保留旧字段名 `value_thousands`，但 2023-01-03 之后的 SEC 申报以美元
# 报告市值。SEC 的 reportDate 是确定季度归属的权威日期；申报日期仍表示信息可用时间。
holdings_df = holdings_df.with_columns(
    pl.col("value_thousands").cast(pl.Float64).alias("reported_value_usd"),
    pl.col("report_date").alias("report_period"),
)

# %% [markdown]
# 只有当所有纳入范围的管理机构都提交申报后，报告季度的数据才完整可用。同一信息表
# 中重复出现的 CIK/CUSIP 行会求和，而非根据行位置任选其一。

# %%
quarter_availability = (
    disclosed_df.with_columns(pl.col("report_date").alias("report_period"))
    .group_by("report_period")
    .agg(pl.col("filing_date").max().alias("timestamp"))
)

# %% [markdown]
# 根据该报告期披露价值最高的记录，为每个 CUSIP 确定统一的发行方名称；若金额并列，
# 则按字典序打破平局。这样，管理机构名称中的空格或缩写不会决定下方使用何种公司名称。
#
# 只有当所有纳入的管理机构都提交了该季度的申报后，季度数据才会进入图。申报截止期为
# 季末后 45 天，因此在这段时间内，最新季度只包含较早提交的机构；若将其他机构的缺席
# 视为真实情况，就会误判为大规模退出，而非覆盖尚未完整。下载器采用相同规则，因此
# 本 Notebook 末尾的重建结果才会与数据文件一致。

# %%
issuer_names = (
    holdings_df.group_by(["cusip", "report_period", "issuer"])
    .agg(pl.col("reported_value_usd").sum().alias("issuer_value_usd"))
    .sort(
        ["cusip", "report_period", "issuer_value_usd", "issuer"],
        descending=[False, False, True, False],
    )
    .unique(subset=["cusip", "report_period"], keep="first", maintain_order=True)
    .select("cusip", "report_period", pl.col("issuer").alias("issuer"))
)
positions_df = (
    holdings_df.group_by(["cik", "cusip", "report_period"])
    .agg(
        pl.col("company_name").sort().first().alias("company_name"),
        pl.col("reported_value_usd").sum().alias("reported_value_usd"),
        pl.col("shares").sum().alias("shares"),
    )
    .filter(pl.col("reported_value_usd") > 0)
    .join(issuer_names, on=["cusip", "report_period"], how="left")
    .join(quarter_availability, on="report_period", how="left")
)

covered_ciks = disclosed_df["cik"].n_unique()
complete_periods = (
    disclosed_df.with_columns(pl.col("report_date").alias("report_period"))
    .group_by("report_period")
    .agg(pl.col("cik").n_unique().alias("n_ciks"))
    .filter(pl.col("n_ciks") == covered_ciks)["report_period"]
    .to_list()
)
if not complete_periods:
    raise ValueError(
        f"No reporting quarter is covered by all {covered_ciks} institutions in the "
        "artifact, so no graph can be built without treating missing filers as exits."
    )
partial_periods = sorted(
    set(positions_df["report_period"].unique().to_list()) - set(complete_periods)
)
if partial_periods:
    print(
        f"Excluded {len(partial_periods)} partially filed quarter(s): "
        f"{', '.join(str(p) for p in partial_periods)}"
    )
positions_df = positions_df.filter(pl.col("report_period").is_in(complete_periods))
# 在 NUM_QUARTERS 缩小显示范围前保留完整数据：与数据生成器一样，持仓变化表使用该
# 数据文件中最近两个完整季度计算。
complete_positions_df = positions_df

if NUM_QUARTERS > 0:
    recent_periods = (
        positions_df["report_period"].unique().sort(descending=True).head(NUM_QUARTERS).to_list()
    )
    positions_df = positions_df.filter(pl.col("report_period").is_in(recent_periods))

assert (
    positions_df.select(pl.struct(["cik", "cusip", "report_period"]).is_duplicated().any()).item()
    is False
)

print(
    f"\nTotal: {len(positions_df):,} aggregated positions across "
    f"{positions_df['report_period'].n_unique()} reporting quarters and "
    f"{positions_df['cik'].n_unique()} institutions"
)

# %% [markdown]
# 每行表示季度末披露的持仓，并不反映两个季度末之间的实际持仓。管理机构可以在季度
# 中途开仓并平仓，而这两项操作均不会在该申报中披露。

# %% [markdown]
# <a id="part-2-bipartite-graph-construction"></a>
#
# ## 第 2 部分：构建二部图
#
# 基础数据结构为**机构 -> 股票**边列表，并附有持仓市值和股数权重，可供图分析和
# 特征导出复用。

# %%
# 获取每个机构—股票组合的最新快照
if len(positions_df) > 0:
    latest_period = positions_df["report_period"].max()
    latest_holdings = positions_df.filter(pl.col("report_period") == latest_period)

    n_inst = latest_holdings["cik"].n_unique()
    n_stocks = latest_holdings["cusip"].n_unique()
    n_edges = len(latest_holdings)

    print("=== Bipartite Graph Structure ===")
    print(f"Institution nodes: {n_inst}")
    print(f"Stock nodes: {n_stocks}")
    print(f"Edges (holdings): {n_edges:,}")
    print(f"Density: {n_edges / (n_inst * n_stocks):.4f}")
    print(f"Avg holdings per institution: {n_edges / n_inst:.0f}")
    print(f"Avg institutions per stock: {n_edges / n_stocks:.2f}")
else:
    latest_holdings = positions_df

# %% [markdown]
# <a id="part-3-co-ownership-analysis"></a>
#
# ## 第 3 部分：共同持仓分析
#
# **核心观点**：共同披露持有人的信息可用于构造股票相似度图，并支持以下分析：
# - 投资组合分散（避免共同持有的股票）
# - 因子构造（将共同持仓作为因子）
# - 风险管理（检测拥挤交易）
#
# 解读下方相似度前，先看上方的图密度。该值表示实际存在的机构—股票边占所有可能
# 边的比例；十家管理机构各自持有数千个标的，因此图并不稀疏。


# %%
def build_ownership_matrix(holdings: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    """根据报告持仓市值，构建机构×股票持仓矩阵。"""
    stocks = sorted(holdings["cusip"].unique().to_list())
    institutions = sorted(holdings["cik"].unique().to_list())
    stock_idx = {s: i for i, s in enumerate(stocks)}
    inst_idx = {c: i for i, c in enumerate(institutions)}

    ownership = np.zeros((len(institutions), len(stocks)), dtype=np.float32)
    for row in holdings.iter_rows(named=True):
        ownership[inst_idx[row["cik"]], stock_idx[row["cusip"]]] = row["reported_value_usd"]

    row_sums = ownership.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return ownership / row_sums, stocks


# %% [markdown]
# <a id="stock-co-ownership-similarity"></a>
#
# ### 股票共同持仓相似度
#
# 将归一化的机构×股票矩阵转换为股票×股票的余弦相似度矩阵，用于拥挤度和持仓重叠分析。
#


# %%
def compute_coownership_matrix(holdings: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    """计算股票层面的共同持仓相似度矩阵。"""
    ownership_norm, stocks = build_ownership_matrix(holdings)
    coown = ownership_norm.T @ ownership_norm
    diag = np.sqrt(np.diag(coown))
    diag[diag == 0] = 1
    similarity = coown / np.outer(diag, diag)
    return similarity, stocks


# %%
if len(latest_holdings) > 0:
    coown_matrix, stock_list = compute_coownership_matrix(latest_holdings)
    np.fill_diagonal(coown_matrix, 0)
    row_idx, col_idx = np.triu_indices_from(coown_matrix, k=1)
    pair_values = coown_matrix[row_idx, col_idx]

    ownership_norm, _ = build_ownership_matrix(latest_holdings)
    holder_counts = (ownership_norm > 0).sum(axis=0)

    print("=== Co-Ownership Matrix ===")
    print(f"Shape: {coown_matrix.shape} over {len(pair_values):,} distinct stock pairs")
    print(f"Pairs sharing no holder at all: {(pair_values == 0).mean():.1%}")
    print(f"Pairs below 1% similarity:      {(pair_values < 0.01).mean():.1%}")
    print(f"Pairs at or above 0.999:        {(pair_values >= 0.999).mean():.1%}")

# %% [markdown]
# <a id="why-so-many-pairs-sit-at-the-maximum"></a>
#
# ### 为何如此多的股票对达到最高值
#
# 该相似度是矩阵两列之间的余弦相似度，每行对应一家机构；此处共有十家机构。若一只
# 股票仅由一家机构持有，其向量便沿着某一坐标轴，因此由同一家机构单独持有的两只
# 股票之间的余弦相似度恰为 1。这并非表示投资者能够辨认二者有任何相似之处，而是
# 因为它们各自只有一个维度的持仓证据，且恰好是同一维度。
#
# 下方的计数展示了这一现象如何影响排名前列的结果。

# %%
if len(latest_holdings) > 0:
    saturated = pair_values >= 0.999
    single_holder_share = float((holder_counts == 1).mean())
    if saturated.any():
        endpoints = np.concatenate(
            [holder_counts[row_idx[saturated]], holder_counts[col_idx[saturated]]]
        )
        one_holder_endpoints = float((endpoints == 1).mean())
        print(
            f"Stocks held by exactly one institution: {(holder_counts == 1).sum():,} of "
            f"{len(holder_counts):,} ({single_holder_share:.0%})"
        )
        print(f"Pairs at similarity >= 0.999: {int(saturated.sum()):,}")
        print(f"  of their endpoints, {one_holder_endpoints:.0%} are single-holder stocks")
        print(f"  median holders per endpoint: {int(np.median(endpoints))}")

# %% [markdown]
# 因此，“共同持仓相似度最高的股票对”并不能说明两种证券之间的实际关系。它只是大量
# 并列结果中的任意一组；Notebook 以前会将其打印到小数点后三位，仿佛发现了某种
# 真实规律。
#
# 直观的修正方法是要求最低持有机构数。下方的扫描会衡量这一要求能带来什么改善，
# 同时说明它仍未解决哪些问题。

# %%
if len(latest_holdings) > 0:
    floor_rows = []
    for floor in (1, 2, 3, 5, 8):
        eligible = np.flatnonzero(holder_counts >= floor)
        if len(eligible) < 2:
            continue
        block = coown_matrix[np.ix_(eligible, eligible)]
        upper = block[np.triu_indices_from(block, k=1)]
        columns = ownership_norm[:, eligible]
        top_share = columns.max(axis=0) / columns.sum(axis=0)
        floor_rows.append(
            {
                "min_holders": floor,
                "stocks": len(eligible),
                "pairs_at_or_above_0999_pct": round(100 * float((upper >= 0.999).mean()), 4),
                "max_similarity": round(float(upper.max()), 4),
                "median_top_holder_share": round(float(np.median(top_share)), 2),
            }
        )
    display(pl.DataFrame(floor_rows))

# %% [markdown]
# 提高持有机构数下限会显著减少相似度饱和现象：各行中处于最高相似度的股票对占比
# 下降了多个数量级。但只有在下限高到几乎排除所有股票时，该比例才会降为零。最后一列
# 解释了原因。
#
# 余弦相似度主要受最大分量影响，而非非零分量的数量。若一只股票由五家机构持有，
# 但其中一家持有绝大部分仓位，那么在此分析中它几乎是一个一维向量；只要两只股票
# 由同一家主导机构持有，无论其他四家的持仓如何，它们的相似度都会接近 1。随着机构
# 数下限提高，最大持有人持仓占比的中位数会下降。这正是扫描中的作用机制：提高持有人
# 下限之所以有效，是因为它间接筛选出了持仓更分散的股票。
#
# 下方的股票对是在持有人数下限为机构总数一半时得分最高的一组，同时打印每只股票的
# 最大单一持仓权重，让读者可以直接观察这一现象，而非仅凭结论。

# %%
if len(latest_holdings) > 0:
    min_holders = max(2, latest_holdings["cik"].n_unique() // 2)
    eligible = holder_counts >= min_holders
    pair_ok = eligible[row_idx] & eligible[col_idx]
    if pair_ok.any():
        candidates = np.flatnonzero(pair_ok)
        best = candidates[np.argmax(pair_values[candidates])]
        stock_a, stock_b = stock_list[row_idx[best]], stock_list[col_idx[best]]
        name_a = latest_holdings.filter(pl.col("cusip") == stock_a)["issuer"].first()
        name_b = latest_holdings.filter(pl.col("cusip") == stock_b)["issuer"].first()
        column_a = ownership_norm[:, row_idx[best]]
        column_b = ownership_norm[:, col_idx[best]]
        print(f"Highest co-ownership among stocks held by at least {min_holders} managers:")
        print(
            f"  {name_a} ({stock_a}), {holder_counts[row_idx[best]]} holders, "
            f"largest weight {column_a.max() / column_a.sum():.0%}"
        )
        print(
            f"  {name_b} ({stock_b}), {holder_counts[col_idx[best]]} holders, "
            f"largest weight {column_b.max() / column_b.sum():.0%}"
        )
        print(f"  Similarity: {pair_values[best]:.5f}")
    else:
        print(f"No pair of stocks is held by {min_holders} or more managers.")

# %% [markdown]
# 该相似度仍然衡量披露持仓权重的一致性，并不反映收益是否共同变动。
#
# 本节最值得沿用的检查并非持有人数下限，而是：对由短向量计算出的任何相似度，都应
# 同时报告持仓集中度。两项指标结合后可以说明结果基于一项还是多项持仓观测，而仅凭
# 相似度无法判断。

# %% [markdown]
# <a id="part-4-institutional-ownership-change"></a>
#
# ## 第 4 部分：机构持仓变化
#
# **构造方式**：汇总机构持仓在不同季度之间的变化。本 Notebook 测量的是该构造指标；
# 该特征是否具有预测未来收益的能力，需要由下游第 11/12 章流程结合价格数据进行
# 实证评估，本例不作此主张。

# %% [markdown]
# <a id="select-comparable-quarter-snapshots"></a>
#
# ### 选择可比较的季度快照
#
# 合并最近两个报告期前，先重命名各期专属字段。


# %%
def select_stock_quarter(df: pl.DataFrame, period, suffix: str) -> pl.DataFrame:
    return df.filter(pl.col("report_period") == period).select(
        "cusip",
        pl.col("issuer_name").alias(f"issuer_{suffix}"),
        pl.col("quarter_value_usd").alias(f"value_{suffix}_usd"),
        pl.col("n_institutions").alias(f"n_institutions_{suffix}"),
    )


# %%
if len(complete_positions_df) > 0 and complete_positions_df["report_period"].n_unique() > 1:
    stock_quarter = complete_positions_df.group_by(["cusip", "report_period"]).agg(
        pl.col("issuer").first().alias("issuer_name"),
        pl.col("reported_value_usd").sum().alias("quarter_value_usd"),
        pl.col("cik").n_unique().alias("n_institutions"),
        pl.col("timestamp").max().alias("timestamp"),
    )
    comparison_periods = stock_quarter["report_period"].unique().sort(descending=True).head(2)
    current_period, prior_period = comparison_periods.to_list()
    current_availability = complete_positions_df.filter(pl.col("report_period") == current_period)[
        "timestamp"
    ].max()
    prior = select_stock_quarter(stock_quarter, prior_period, "q1")
    current = select_stock_quarter(stock_quarter, current_period, "q2")
    qoq = (
        prior.join(current, on="cusip", how="full", coalesce=True)
        .with_columns(
            pl.coalesce("issuer_q2", "issuer_q1").alias("issuer_name"),
            pl.lit(current_availability).alias("timestamp"),
            pl.col("value_q1_usd").fill_null(0),
            pl.col("value_q2_usd").fill_null(0),
            pl.col("n_institutions_q1").fill_null(0),
            pl.col("n_institutions_q2").fill_null(0),
        )
        .with_columns(
            (pl.col("value_q2_usd") - pl.col("value_q1_usd")).alias("value_change_usd"),
            pl.max_horizontal("n_institutions_q1", "n_institutions_q2").alias("n_institutions"),
            pl.when(pl.col("value_q1_usd") > 0)
            .then((pl.col("value_q2_usd") - pl.col("value_q1_usd")) / pl.col("value_q1_usd"))
            .otherwise(None)
            .alias("pct_change"),
        )
    )
else:
    qoq = None
    print("Need multiple quarters for ownership-change analysis")

# %% [markdown]
# <a id="inspect-ownership-change-leaders-and-exits"></a>
#
# ### 检查持仓变化最大者和退出者
#
# 使用季度环比变化表识别机构整体买入、卖出、新增持仓和完全退出。
#
# 该比较使用所有纳入的管理机构都已申报的最近两个季度，因此某家管理机构未出现在
# 最新季度时，不会被误解为大规模退出。

# %%
if qoq is not None:
    print("=== Institutional Ownership Changes ===")

    top_buys = (
        qoq.filter(pl.col("value_change_usd") > 0)
        .sort("value_change_usd", descending=True)
        .head(10)
    )
    print("\nTop 10 Institutional Buys (by $ change):")
    print(
        top_buys.select(
            [
                "issuer_name",
                pl.col("cusip").str.slice(-4).alias("cusip_tail"),
                "n_institutions",
                "value_q1_usd",
                "value_q2_usd",
                "value_change_usd",
            ]
        ).head(10)
    )

    top_sells = qoq.filter(pl.col("value_change_usd") < 0).sort("value_change_usd").head(10)
    print("\nTop 10 Institutional Sells (by $ change):")
    print(
        top_sells.select(
            [
                "issuer_name",
                pl.col("cusip").str.slice(-4).alias("cusip_tail"),
                "n_institutions",
                "value_q1_usd",
                "value_q2_usd",
                "value_change_usd",
            ]
        ).head(10)
    )

    new_positions = qoq.filter(pl.col("value_q1_usd") == 0).filter(pl.col("value_q2_usd") > 0)
    exits = qoq.filter(pl.col("value_q2_usd") == 0).filter(pl.col("value_q1_usd") > 0)
    print(f"\nNew positions initiated: {len(new_positions)}")
    print(f"Complete exits: {len(exits)}")

# %% [markdown]
# 新建仓位和完全退出均按已披露价值为零进行定义，因此只要管理机构跨越披露门槛，
# 无论方向如何，都会显示为一次变化。

# %% [markdown]
# <a id="part-5-crowding-descriptors"></a>
#
# ## 第 5 部分：拥挤度描述指标
#
# 每只股票计算两个量。**广度**是持有该股票的纳入管理机构数。**持仓 HHI** 是这些
# 机构披露持仓价值占比的赫芬达尔指数：机构持有金额相近时，HHI 会降至接近持有
# 机构数的倒数；若由一家机构主导，则会上升至接近 1。
#
# 下方的拥挤度分数用广度除以 HHI，两者共同决定排序，而非由其中一项主导。持有机构数
# 决定分数上限：若 `n` 家机构持有相同金额，HHI 为 `n` 的倒数，拥挤度分数为 `n` 的平方，这是该持有人数
# 所能达到的最高分。集中度会使分数低于此上限，甚至足以让较少持有人数的股票排名高于
# 持有人数更多的股票：三家机构均分持仓时分数为 9；四家持仓中若一家占绝大多数，分数
# 则约为 4。
#
# 因此，该分数只是当前管理机构范围内的描述性排序；它没有计量单位，在此范围之外也
# 没有意义，解读时还需同时查看旁边两列。本 Notebook 不观测交易、清仓或价格冲击。

# %%
if len(latest_holdings) > 0:
    crowding = latest_holdings.group_by("cusip").agg(
        [
            pl.col("issuer").first().alias("issuer_name"),
            pl.col("cik").n_unique().alias("n_institutions"),
            pl.col("reported_value_usd").sum().alias("total_inst_value_usd"),
# 持仓 HHI（越低表示越分散、拥挤度分数越高）
            (pl.col("reported_value_usd") / pl.col("reported_value_usd").sum())
            .pow(2)
            .sum()
            .alias("ownership_hhi"),
        ]
    )

# %%
if len(latest_holdings) > 0:
    crowding = crowding.with_columns(
# 拥挤度分数：机构数量越多、持仓越分散，分数越高。
        (pl.col("n_institutions") / pl.col("ownership_hhi").clip(lower_bound=0.01)).alias(
            "crowding_score"
        )
    )
    if not crowding.select(
        pl.all_horizontal(
            pl.col("ownership_hhi").is_finite(), pl.col("crowding_score").is_finite()
        ).all()
    ).item():
        raise RuntimeError(
            "Crowding descriptors must be finite for every retained equity position."
        )
    crowding = crowding.sort(
        ["crowding_score", "total_inst_value_usd", "cusip"],
        descending=[True, True, False],
    )

    print("=== Crowding Descriptors ===")
    print("\nMost crowded positions (held by many funds with similar weights):")
    print(
        crowding.select(
            [
                "issuer_name",
# 同一家公司的两类股票分别对应两个 CUSIP，也会形成两行记录。
# 若不保留标识符，这两行可能被误认为重复行。
                pl.col("cusip").str.slice(-4).alias("cusip_tail"),
                "n_institutions",
                "total_inst_value_usd",
                "ownership_hhi",
                "crowding_score",
            ]
        ).head(15)
    )

# 持仓集中的标的（基金数量少，投资确信度高）
    concentrated = crowding.filter(pl.col("n_institutions") == 1).sort(
        "total_inst_value_usd", descending=True
    )
    print(f"\nConcentrated bets (single-fund positions): {len(concentrated)}")
    if len(concentrated) > 0:
        display(
            concentrated.select(
                "issuer_name",
                pl.col("cusip").str.slice(-4).alias("cusip_tail"),
                "total_inst_value_usd",
            ).head(10)
        )

# %% [markdown]
# 高分股票是多数纳入机构持仓规模相近的标的。该结构是否能预测清算压力，需要结合价格
# 数据进行实证检验，本例没有使用价格数据。

# %% [markdown]
# <a id="part-6-institution-similarity-network"></a>
#
# ## 第 6 部分：机构相似度网络
#
# 哪些机构的投资组合相似？这可用于：
# - 识别策略集群
# - 比较共同披露的持仓
# - 理解市场结构


# %%
def build_portfolio_vectors(
    holdings: pl.DataFrame,
) -> tuple[list[str], dict[str, str], dict[str, np.ndarray]]:
    """构建归一化投资组合向量，并以机构 CIK 为键。"""
    stocks = sorted(holdings["cusip"].unique().to_list())
    institutions = sorted(holdings["cik"].unique().to_list())
    inst_names = {
        row["cik"]: row["company_name"]
        for row in holdings.select(["cik", "company_name"])
        .sort(["cik", "company_name"])
        .unique(subset="cik", keep="first", maintain_order=True)
        .iter_rows(named=True)
    }

    stock_idx = {s: i for i, s in enumerate(stocks)}

# 构建投资组合向量
    portfolios = {}
    for inst in institutions:
        inst_holdings = holdings.filter(pl.col("cik") == inst)
        vec = np.zeros(len(stocks))
        total_val = inst_holdings["reported_value_usd"].sum()
        if total_val > 0:
            for row in inst_holdings.iter_rows(named=True):
                vec[stock_idx[row["cusip"]]] = row["reported_value_usd"] / total_val
        portfolios[inst] = vec

    return institutions, inst_names, portfolios


# %% [markdown]
# <a id="pairwise-institution-similarity"></a>
#
# ### 机构两两相似度
#
# 复用归一化后的投资组合向量，计算机构之间的余弦相似度。该指标突出显示策略重叠，
# 而非股票层面的共同持仓。
#
# %%
def compute_institution_similarity(holdings: pl.DataFrame) -> pl.DataFrame:
    """根据投资组合重叠，计算机构两两之间的相似度。"""
    institutions, inst_names, portfolios = build_portfolio_vectors(holdings)

# 计算两两余弦相似度
    similarities = []
    for i, inst1 in enumerate(institutions):
        for inst2 in institutions[i + 1 :]:
            v1, v2 = portfolios[inst1], portfolios[inst2]
            norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if norm1 > 0 and norm2 > 0:
                sim = np.dot(v1, v2) / (norm1 * norm2)
            else:
                sim = 0

            similarities.append(
                {
                    "inst1": inst_names.get(inst1, inst1),
                    "inst2": inst_names.get(inst2, inst2),
                    "similarity": sim,
                }
            )

    return pl.DataFrame(similarities).sort(
        ["similarity", "inst1", "inst2"],
        descending=[True, False, False],
    )


# %%
if len(latest_holdings) > 0 and latest_holdings["cik"].n_unique() > 1:
    inst_similarity = compute_institution_similarity(latest_holdings)

    print("=== Institution Similarity (Portfolio Overlap) ===")
    print("\nMost similar pairs:")
    display(inst_similarity.head(10))

    print("\nLeast similar pairs (most diversifying):")
    display(inst_similarity.tail(5))

# %% [markdown]
# 该相似度基于每个数千维的投资组合权重向量，因此不会像股票层面的相似度那样饱和。
# 它衡量的是披露股票多头权重的一致性；而这些披露持仓只占多数管理机构实际投资组合
# 的一部分。

# %% [markdown]
# <a id="part-7-visualization"></a>
#
# ## 第 7 部分：可视化
#
# 这些图将持仓图转化为投资组合诊断指标，以研究者可检查的形式区分持仓广度、持仓确信度、
# 拥挤度和持仓变化。

# %%
if len(latest_holdings) > 0:
# 图 1：按机构展示持仓分布
    inst_stats = (
        latest_holdings.group_by(["cik", "company_name"])
        .agg(
            [
                pl.col("cusip").n_unique().alias("n_holdings"),
                (pl.col("reported_value_usd").sum() / 1e9).alias("total_value_usd_bn"),
            ]
        )
        .with_columns(pl.col("company_name").alias("institution_name"))
        .sort("total_value_usd_bn")
    )

    fig1 = go.Figure(
        go.Bar(
            x=inst_stats["total_value_usd_bn"],
            y=inst_stats["institution_name"],
            orientation="h",
            marker_color=COLORS["blue"],
            customdata=inst_stats["n_holdings"],
            hovertemplate="%{y}<br>Value: $%{x:.1f}B<br>Positions: %{customdata}<extra></extra>",
        )
    )
    fig1.update_layout(
        title="Disclosed position value by manager, latest complete quarter",
        xaxis_title="Reported position value (USD billions)",
        yaxis_title=None,
        height=500,
        showlegend=False,
        margin=dict(l=200),
    )
    show_plotly_with_alt(
        fig1,
        "A horizontal bar chart of ten managers' disclosed long-equity value in billions of "
        "dollars, longest at the top. Berkshire Hathaway leads by a wide margin, AQR Capital "
        "follows, then Citadel, Millennium and D. E. Shaw close together at about half "
        "Berkshire's length. Renaissance, Point72, Tiger Global and Bridgewater are shorter "
        "again, and Two Sigma Securities is last with a bar barely distinguishable from zero.",
    )

# %% [markdown]
# 条形长度表示披露的美元持仓金额，悬停时显示持仓数量。管理机构若投资组合广而分散，
# 会持有大量小仓位；若投资组合集中，则持有少数大仓位。这一区别无法仅从条形图看出。

# %%
if len(latest_holdings) > 0:
# 图 2：所有机构的主要持仓
    top_stocks = (
        latest_holdings.group_by("cusip")
        .agg(
            [
                pl.col("issuer").first().alias("issuer"),
                pl.col("cik").n_unique().alias("n_institutions"),
                (pl.col("reported_value_usd").sum() / 1e9).alias("total_value_usd_bn"),
            ]
        )
        .sort(
            ["n_institutions", "total_value_usd_bn", "cusip"],
            descending=[True, True, False],
        )
        .head(20)
        .with_columns(
            (pl.col("issuer") + pl.lit(" [") + pl.col("cusip").str.slice(-4) + pl.lit("]")).alias(
                "display_label"
            )
        )
    )

# %% [markdown]
# 使用水平条形图展示按持仓广度确定性筛选的结果。CUSIP 后缀确保每个分类标签唯一。

# %%
if len(latest_holdings) > 0:
    top_stocks_pd = top_stocks.sort("total_value_usd_bn", descending=False).to_pandas()
    fig2 = go.Figure(
        go.Bar(
            x=top_stocks_pd["total_value_usd_bn"],
            y=top_stocks_pd["display_label"],
            orientation="h",
            marker_color=COLORS["blue"],
            customdata=top_stocks_pd["n_institutions"],
            hovertemplate="%{y}<br>Value: $%{x:.1f}B<br>Managers: %{customdata}<extra></extra>",
        )
    )
    fig2.update_layout(
        title="The twenty most broadly held disclosed positions",
        xaxis_title="Reported position value (USD billions)",
        yaxis_title=None,
        height=600,
        margin=dict(l=330),
    )
    show_plotly_with_alt(
        fig2,
        "A horizontal bar chart of twenty holdings, each labelled with the issuer name and the "
        "last four characters of its CUSIP, longest at the top. Apple is roughly twice the "
        "length of the second bar and the lengths fall away steeply after the first five, with "
        "the last several close to zero. Two rows carry the same issuer name with different "
        "CUSIP suffixes, which are its two share classes.",
    )

# %% [markdown]
# 此处先按广度、再按持仓价值选择标的，因此条形长度排序与选出这 20 个标的时的排序
# 不同。广度描述披露持仓的机构数量，并非该标的未来走势的证据。

# %% [markdown]
# 按变化幅度的绝对值选择，而非按变化正负选择。若按有符号变化排序并取前几项，图中
# 就只会出现增加值，而零线本应引导读者观察四个象限。

# %%
if qoq is not None and len(qoq) > 0:
    momentum_plot = (
        qoq.filter(pl.col("n_institutions") >= 2)
        .filter(pl.col("pct_change").is_not_null())
        .sort(pl.col("value_change_usd").abs(), descending=True)
    )

    if len(momentum_plot) > 0:
        mom_pd = momentum_plot.head(50).to_pandas()
        mom_pd["pct_change_pct"] = (100 * mom_pd["pct_change"]).clip(lower=-100, upper=500)
        mom_pd["value_change_usd_bn"] = mom_pd["value_change_usd"] / 1e9
        fig3 = go.Figure(
            go.Scatter(
                x=mom_pd["pct_change_pct"],
                y=mom_pd["value_change_usd_bn"],
                mode="markers",
                marker=dict(color=COLORS["blue"], size=9, opacity=0.75),
                text=mom_pd["issuer_name"],
                hovertemplate=(
                    "%{text}<br>Change: %{x:.1f}%<br>Value change: $%{y:.2f}B<extra></extra>"
                ),
            )
        )
        fig3.update_layout(
            title="Quarter-over-quarter ownership change, percentage against dollars",
            xaxis_title="Change in reported value (%, clipped to [-100, 500])",
            yaxis_title="Change in reported value (USD billions)",
            height=520,
            showlegend=False,
        )
        fig3.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
        fig3.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
        show_plotly_with_alt(
            fig3,
            "A scatter of fifty holdings, percentage change in reported value on the horizontal "
            "axis against dollar change in billions on the vertical, with dashed reference lines at "
            "zero on both. The points form a low band close to the horizontal zero line and spread "
            "the full width of the percentage axis; two sit far above the band at a modest "
            "percentage change, and two sit at the far right of the percentage axis with a small "
            "dollar change. The two axes rank the same holdings differently.",
        )

# %% [markdown]
# 展示美元变化绝对值最大的 50 个变动，涵盖增减两个方向。横轴会裁剪到标签指定的边界，
# 因此落在任一边缘的点可能达到或超过上限，不一定恰好等于上限。
#
# 同时展示两个轴，是因为它们所表达的信息不同。小基数上的大百分比变化，美元金额仍
# 可能很小；横轴最靠右的点并非纵轴最高的点。

# %% [markdown]
# <a id="part-8-feature-engineering-for-ml-models"></a>
#
# ## 第 8 部分：机器学习特征工程
#
# 创建点时特征，以便与价格数据关联并进行验证。

# %%
if len(latest_holdings) > 0:
# 用于机器学习的股票级特征
    stock_features = (
        latest_holdings.group_by("cusip")
        .agg(
            [
                pl.col("issuer").first().alias("issuer_name"),
# 持仓广度
                pl.col("cik").n_unique().alias("n_inst_holders"),
# 持仓价值集中度
                pl.col("reported_value_usd").sum().alias("total_inst_value_usd"),
                pl.col("reported_value_usd").mean().alias("avg_position_size_usd"),
                pl.col("reported_value_usd").std().fill_null(0).alias("position_size_std_usd"),
                pl.col("timestamp").max().alias("timestamp"),
# 持仓集中度（HHI）
                (pl.col("reported_value_usd") / pl.col("reported_value_usd").sum())
                .pow(2)
                .sum()
                .alias("ownership_hhi"),
            ]
        )
        .with_columns(
            [
# 广度的分母为图中纳入的管理机构数，与数据生成器保持一致。
                (pl.col("n_inst_holders") / latest_holdings["cik"].n_unique()).alias(
                    "inst_coverage_pct"
                ),
                (
                    pl.col("position_size_std_usd")
                    / pl.col("avg_position_size_usd").clip(lower_bound=1)
                ).alias("position_cv"),
            ]
        )
        .sort("cusip")
    )

    print("=== Stock-Level Features for ML ===")
    print(f"Features generated for {len(stock_features)} stocks")
    print("\nFeature summary:")
    print(stock_features.describe())

# %% [markdown]
# 每项特征都对应季度末的持仓状态，并在可用时间戳处才可使用，而非季度末当日。此处
# 未验证这些特征能够保持信息价值多长时间。
# %%
if len(latest_holdings) > 0:
# 如有可用数据，则加入动量特征。
    if qoq is not None and len(qoq) > 0:
        momentum_features = qoq.select(
            [
                "cusip",
                pl.col("value_change_usd").alias("inst_value_change_usd"),
                pl.col("pct_change").alias("inst_pct_change"),
            ]
        )
        stock_features = (
            stock_features.join(momentum_features, on="cusip", how="left")
            .with_columns(pl.col("inst_value_change_usd").fill_null(0))
            .sort("cusip")
        )
        print("Added momentum features")
    else:
# 一个完整季度：数据生成器仍会输出这两列，因此此处与其保持一致。
        stock_features = stock_features.with_columns(
            pl.lit(0.0, dtype=pl.Float64).alias("inst_value_change_usd"),
            pl.lit(None, dtype=pl.Float64).alias("inst_pct_change"),
        ).sort("cusip")
        print("Single complete quarter: momentum columns emitted as 0.0 / null")

    display(stock_features.head(10))

# %% [markdown]
# <a id="canonical-artifact-parity"></a>
#
# ### 与规范数据文件的一致性
#
# 确认下载器输出的最新季度边列表和特征文件与上方构造的对象一致，而非过期快照。

# %%
if len(latest_holdings) > 0:
    expected_edges = latest_holdings.select(
        pl.col("cik").alias("institution_id"),
        pl.col("cusip").alias("stock_id"),
        pl.col("company_name").alias("institution_name"),
        pl.col("issuer").alias("stock_name"),
        pl.col("reported_value_usd").alias("weight_value"),
        pl.col("shares").alias("weight_shares"),
        pl.col("report_period").alias("report_date"),
        "timestamp",
    )
    canonical_edges = load_13f_edges()
    canonical_features = load_13f_stock_features()
    assert_frame_equal(
        expected_edges.sort(["institution_id", "stock_id"]),
        canonical_edges.sort(["institution_id", "stock_id"]),
        check_row_order=True,
    )
    assert_frame_equal(
        stock_features.sort("cusip"),
        canonical_features.sort("cusip"),
        check_row_order=True,
        rel_tol=1e-6,
    )
    print("Canonical edge and stock-feature artifact parity: PASS")

# %% [markdown]
# 上方的断言是本节重点：Notebook 重建下载器写出的内容并检查两个数据框是否相等，
# 使读者能看到随附数据文件是如何构建的，而非盲目信任。如果二者发生偏差，会在此处
# 失败，而不是等到第 23 章出现难以解释的数值。

# %% [markdown]
# <a id="part-9-artifacts-on-disk"></a>
#
# ## 第 9 部分：磁盘上的数据文件
#
# 规范下载器会将所有图数据文件（持仓、边列表、股票特征、共同持仓矩阵、股票列表）
# 写入 `$ML4T_DATA_PATH/equities/positioning/13f/`。第 23 章的 Notebook 通过
# `load_13f_edges()` 和 `load_13f_stock_features()` 直接读取这些文件。本 Notebook
# 是持仓数据文件的消费者，而非生产者；上方的派生表仅供检查和教学使用。

# %%
print("=== Canonical 13F Artifacts ===")
print("Writer:    data/equities/positioning/13f_download.py")
print("Location:  $ML4T_DATA_PATH/equities/positioning/13f/")
print("Files:     institutional_holdings.parquet")
print("           institution_stock_edges.parquet")
print("           stock_features.parquet")
print("           coownership_matrix.npy")
print("           coownership_stocks.txt")
print("Loaders:   load_institutional_holdings_13f(), load_13f_edges(),")
print("           load_13f_stock_features()")

# %% [markdown]
# <a id="results-interpretation"></a>
#
# ## 结果解读
#
# **共同持仓结构。** 该图并不稀疏，具体数值见第 2、3 部分：二部图密度、无共同持有人
# 的股票对占比，以及相似度达到最高值的股票对占比。十家大型管理机构各自持有数千个
# 标的，会形成高密度图；由于每只股票由十个数值描述，相似度也会饱和。这两点都取决于
# 管理机构范围，而非机构持仓的普遍属性；扩大管理机构范围会改变它们。
#
# **机构持仓变化。** 季度环比变化描述了所有纳入的管理机构均已申报的最近两个季度
# 之间，报告持仓总量如何变化。可用时间戳记录这些快照从何时开始可观测。本例未提出
# 或检验持仓持续性及未来收益预测能力的主张。
#
# **拥挤度。** 该分数以持仓广度除以所有权集中度；第 5 部分说明了这一指标的性质：
# 持有人数量决定其平方所形成的上限，而持仓集中度会使股票得分降至上限以下，差异
# 可能大到让持有人较少但权重均衡的标的超过持有人较多但分布不均的标的。该指标描述
# 披露的持仓结构，不观测清算或价格冲击，也不能在当前管理机构范围之外解读。

# %% [markdown]
# <a id="summary-what-we-can-do-with-13f-data"></a>
#
# ## 小结：13F 数据的用途
#
# <a id="implemented-features"></a>
#
# ### 已实现的特征
#
# | 特征 | 描述 | 用途 |
# |---------|-------------|----------|
# | `n_inst_holders` | 持有该股票的机构数 | 拥挤风险 |
# | `total_inst_value_usd` | 报告持仓总价值（美元） | 持仓规模 |
# | `ownership_hhi` | 持仓集中度 | 拥挤风险 |
# | `inst_value_change_usd` | 季度环比持仓价值变化 | 持仓变化 |
# | `inst_pct_change` | 报告持仓价值的比例变化 | 持仓变化 |
# | 共同持仓矩阵 | 股票之间的相似度 | 聚类、GNN |

# %%
print("\n=== Analysis Summary ===")
if len(positions_df) > 0:
    print(f"Institutions: {positions_df['cik'].n_unique()}")
    print(f"Unique stocks: {positions_df['cusip'].n_unique()}")
    print(f"Aggregated positions: {len(positions_df):,}")
    try:
        print(f"Stock features (derived): {len(stock_features)}")
    except NameError:
        print("Stock features (derived): 0")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. SEC 13F 申报文件提供了机构股票持仓的结构化、机器可读视图。规范下载器
#    `data/equities/positioning/13f_download.py` 遍历 EDGAR，并写出归一化持仓数据文件；
#    本 Notebook 通过 `load_institutional_holdings_13f()` 读取该文件。
# 2. **余弦相似度的有效维度取决于权重，而非非零值的数量。** 此处每只股票由十个值
#    描述，每家管理机构对应一个维度；超过三分之一的股票仅由一家机构持有。只要两只
#    股票的唯一持有人相同，它们的相似度就是 1。这解释了为何数百万组股票对都处于
#    相似度上限，“最高相似度股票对”只是并列组中的任意选择。提高持有人数要求可以
#    减少这种现象，但即使要求每只股票至少由五家机构持有，最高相似度对仍为 1，原因是
#    同一家机构仍持有两只股票的绝大部分仓位。第 3 部分测量了这两种现象；应从中吸取
#    的经验是：对短向量计算相似度时，应同时报告持仓集中度。
# 3. **拥挤度分数融合了两项指标，且二者都发挥作用。** 持有人数量除以所有权 HHI 后，
#    仅当持有人权重均等时，分数才达到最高值，即持有人数的平方。持仓集中会降低得分，
#    降幅可能足以让三家机构均衡持有的股票超过由四家持有、但其中一家占主导的股票。
#    该指标不是在广度排名上增加平局裁决，其数值在当前管理机构范围之外也没有意义。
#    季度环比变化和持仓集中度都是描述性候选特征；其预测价值需要通过点时收益研究验证。
# 4. **机构身份应使用 CIK，名称应取自申报文件。** 若手写的显示名称与申报方不符，
#    下游所有表格都会为管理机构错误命名。本 Notebook 曾将一个 CIK 标为
#    “Two Sigma Investments”，但其实际申报方为 Two Sigma Securities，代表另一种投资组合。
# 5. 45 天的申报期限限制了实时应用；`timestamp` 记录所有纳入管理机构的完整持仓快照
#    何时可用。
#
# **章节关联**：
# - **第 23 章（知识图谱）**：将二部图用于 GNN 消息传递。
# - **第 11 章（机器学习流程）**：将特征与价格数据关联，用于横截面模型。
# - **第 12 章（梯度提升）**：将拥挤度和持仓变化作为树模型特征。
# - **第 24 章（自主智能体）**：使用自然语言查询机构持仓。
#
# **局限性**：
# - 仅包含股票多头持仓（不含空头和衍生品）。
# - 资产管理规模超过 1 亿美元的门槛会排除规模较小的基金。
# - 保密处理豁免会隐藏部分持仓。
#
# **下一步**：第 23 章将这些持仓关联转换为结构化图表示；第 24 章则在智能体工作流中
# 使用相同的实体。
