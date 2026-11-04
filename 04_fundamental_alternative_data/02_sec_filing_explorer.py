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
# <a id="edgartools-interactive-sec-filing-analysis"></a>
#
# # EdgarTools：交互式 SEC 申报文件分析
#
# **第 4 章：基本面与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.1 节（时点数据管线）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 每家美国上市公司都要向美国证券交易委员会（SEC）提交财务报表、内部人交易和机构持仓信息，SEC 会通过免费的 EDGAR
# 接口发布这些资料。原始接口返回 XML 和 HTML 文档。EdgarTools 是封装该接口的 Python 库，可直接返回对象：公司对象、
# 申报文件列表，以及已从申报 XBRL 标签解析出的利润表。
#
# 本 Notebook 会完整走查一次这套接口，使本章后续 Notebook 可以直接使用所需功能，而不必重复介绍该库。内容包括查找公司、
# 筛选申报文件、提取三张财务报表、读取 Form 4 内部人交易和 Form 13F 持仓报告，以及按表格类型搜索整个申报索引。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 按股票代码或 SEC 分配的中央索引键（CIK）查找公司；
# - 将公司的申报文件筛选为一种表格类型，并读取其中最新的一份；
# - 从 10-K 中提取利润表、资产负债表和现金流量表；
# - 阅读报告公司高管或董事交易的 Form 4 申报，并识别其中记录的交易类型；
# - 阅读报告大型投资管理机构季度股票持仓的 Form 13F 申报，并衡量披露组合的集中度；
# - 按表格类型和日期范围搜索整个 EDGAR 申报索引。
#
# <a id="cross-references"></a>
#
# ## 相关 Notebook
#
# - [`03_sec_form4_insider_transactions`](03_sec_form4_insider_transactions.ipynb)：Form 4 XML 解析；
# - [`04_sec_xbrl_fundamentals`](04_sec_xbrl_fundamentals.ipynb)：通过 XBRL Frames API 获取横截面数据。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# SEC 要求每个请求都通过 `User-Agent` 请求头标明发送者姓名和电子邮件地址，并会拒绝占位地址。这不是 API 密钥，也无需
# 注册：启动 Jupyter 前，请在仓库根目录的 `.env` 文件中 `EDGAR_IDENTITY` 一行填写你自己的姓名和电子邮件。
#
# ```
# EDGAR_IDENTITY=Jane Doe jane@example.org
# ```
#
# <a id="when-to-use-edgartools"></a>
#
# ## EdgarTools 的适用场景
#
# | 使用场景 | EdgarTools 的适用程度 |
# |----------|----------------|
# | 单家公司探索 | 非常适合 |
# | 提取财务报表 | 非常适合 |
# | Form 4/13F 结构化数据 | 非常适合 |
# | 批量下载数千份申报 | 使用 SEC 批量档案 |
# | 横截面基本面数据 | 使用 XBRL Frames API |
#
# <a id="two-timestamps-and-which-one-a-backtest-may-use"></a>
#
# ## 两种时间戳，以及回测应使用哪一种
#
# 每份申报都包含两个日期。**报告期末**是报表所覆盖的会计日期；**申报日期**是文件提交至 EDGAR 并公开的日期。10-K
# 通常在报告期结束后一至三个月提交，因此若模型按报告期末关联基本面数值，就会使用当时尚未公开的信息。回测时应将
# 申报日期作为 as-of 时间戳。本 Notebook 用于探索，而非构建数据流水线，因此会同时展示两个日期。

# %%
"""EdgarTools 交互式 SEC 文件分析：探索 SEC 申报文件、财务报表和内部人交易。"""

import os
import warnings
from datetime import date, timedelta

# 导入 EdgarTools 5.x 时，其三个模块会各因重新导出的旧版 HTML 辅助函数触发一条 DeprecationWarning。
# 每次导入都会出现相同的三条警告，且这些警告与数据无关。
# 因此按警告类别和模块进行过滤。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="edgar")

import plotly.graph_objects as go
import polars as pl
from edgar import Company, find, get_filings, set_identity

# 导入 utils.style 会在整个仓库注册并启用 ML4T Plotly 模板，
# 其中包含统一的调色板、字体和网格线；因此图形会继承本书的样式。
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# <a id="the-filers-this-notebook-reads-and-why-each-was-chosen"></a>
#
# ### 本 Notebook 选取的申报人及原因
#
# 四家公司分别代表四种申报场景。Apple 自 20 世纪 80 年代起提交年度报告，且标签清晰，因此其 10-K 是第 3 部分读取
# XBRL 财务报表的可靠案例。Tesla 内部人提交 Form 4 的频率很高，最近 10 份申报覆盖的是几天而非几年，因此固定读取
# 最近 10 份就能找到实际交易。Berkshire Hathaway 的 13F 在大型管理机构中集中度较高，其持仓能展示图表要揭示的集中
# 现象，而不是一条平坦的柱形。Microsoft 则用于演示名称搜索。
#
# 下方三个数值设置控制的是数量，而不是方法选择：扫描多少份 Form 4、抽取多少家发行人，以及向前搜索索引多长时间。
# 更换股票代码会改变 Notebook 的演示对象；若某家公司的申报较少，就需要扩大 Form 4 搜索窗口，才能找到买入或卖出交易，
# 而非股份授予。

# %% tags=["parameters"]
# 生产环境使用默认值；CI 中由 Papermill 注入覆盖参数。
DEMO_TICKER = "AAPL"  # 其 10-K 用于读取第 3 部分的 XBRL 财务报表
INSIDER_TICKER = "TSLA"  # Form 4 申报频繁，较短的窗口也能找到交易
MANAGER_TICKER = "BRK-A"  # 其 13F 持仓集中度较高，适合展示集中度图表
SEARCH_NAME = "Microsoft"  # 用于申报人索引搜索的名称
N_RECENT_FORM4 = 10  # 扫描 Form 4 申报的数量，以查找卖出记录
N_TOP_HOLDINGS = 10  # 集中度图表显示的发行人数量；申报人总数约为 90
RECENT_FILING_DAYS = 7  # 申报索引的搜索窗口；EDGAR 只在工作日发布文件

# %%
edgar_identity = os.environ.get("EDGAR_IDENTITY")
if not edgar_identity:
    raise RuntimeError(
        "EDGAR_IDENTITY is not set. The SEC requires a real User-Agent - your "
        "name and email - on every EDGAR request, and blocks placeholder "
        "addresses. It is not an API key and there is nothing to sign up for.\n"
        "Put your own name and email on the EDGAR_IDENTITY line of the .env "
        "file in the repository root:\n"
        "    EDGAR_IDENTITY=Jane Doe jane@example.org\n"
        ".env is read once, when the process starts, so then restart this "
        "notebook's kernel (Kernel -> Restart Kernel). On the Docker path, stop "
        "Jupyter Lab and run `docker compose up ml4t` again - `docker compose "
        "restart` keeps the environment the container was created with."
    )
set_identity(edgar_identity)

# %% [markdown]
# ---
# <a id="part-1-finding-a-company"></a>
#
# ## 第 1 部分：查找公司
#
# EDGAR 使用中央索引键（CIK）识别申报人，这是 SEC 在公司首次注册时分配的编号。股票代码会变化，公司也可能更名；CIK
# 不会变，因此本章的映射最终都以它为键。`Company` 两种格式都接受：股票代码，以及带或不带 EDGAR URL 中前导零的 CIK。

# %%
company = Company(DEMO_TICKER)

print(f"Name: {company.name}")
print(f"CIK: {company.cik}")
print(f"Tickers: {company.tickers}")
print(f"SIC code: {company.sic}")

# %% [markdown]
# 上方显示的标准行业分类（SIC）代码是 SEC 为申报人指定的行业标签。它较为粗略，且由公司而非数据供应商指定，但这是每份
# 申报都免费附带的唯一行业字段；没有授权行业分类数据时，可将其作为合理的替代方案。

# %%
tesla_by_cik = Company("1318605")
tesla_padded = Company("0001318605")

print(f"CIK 1318605 resolves to: {tesla_by_cik.name}")
print(f"Zero-padded form resolves to: {tesla_padded.name}")

# %% [markdown]
# 不知道 CIK 时，`find` 可以按名称搜索申报人索引，并返回带匹配分数的候选项。它适合探索，但不应作为流水线映射依据；
# 本章后续的实体解析 Notebook 会把名称匹配作为一个需要专门处理的问题。

# %%
find(SEARCH_NAME)

# %% [markdown]
# ---
# <a id="part-2-retrieving-filings"></a>
#
# ## 第 2 部分：获取申报文件
#
# 每位申报人的完整申报历史都可以作为一个集合获取，再按表格类型缩小范围。表格类型用于区分年度报告、季度报告、重大
# 事项披露和内部人交易。

# %%
all_filings = company.get_filings()
annual_reports = company.get_filings(form="10-K")
quarterly_reports = company.get_filings(form="10-Q")
current_reports = company.get_filings(form="8-K")

print(f"All filings: {len(all_filings)}")
print(f"10-K, the annual report: {len(annual_reports)}")
print(f"10-Q, the quarterly report: {len(quarterly_reports)}")
print(f"8-K, disclosure of a material event: {len(current_reports)}")

# %% [markdown]
# `latest()` 获取集合中最新的一份申报。`is_xbrl` 标志表示申报是否包含机器可读的财务标签，据此可判断财务报表能否
# 直接作为表格读取，还是必须从文档文本中解析。SEC 自 2009 年起要求大型申报人使用 XBRL，自 2011 年起要求所有申报人
# 使用 XBRL。

# %%
latest_10k = annual_reports.latest()

print(f"Filing date: {latest_10k.filing_date}")
print(f"Accession number: {latest_10k.accession_no}")
print(f"Carries XBRL tags: {bool(latest_10k.is_xbrl)}")

# %% [markdown]
# 表格类型列表可一次选择多个类型。Form 3、4 和 5 属于内部人申报系列：某人新成为公司高管、董事或大股东时提交 Form 3；
# 此后每笔交易需在两个工作日内提交 Form 4；Form 5 则在年末申报不受 Form 4 时限约束的交易。

# %%
insider_forms = company.get_filings(form=["3", "4", "5"])
print(f"Insider filings across forms 3, 4 and 5: {len(insider_forms)}")

# %% [markdown]
# ---
# <a id="part-3-financial-statements-from-xbrl"></a>
#
# ## 第 3 部分：从 XBRL 获取财务报表
#
# 10-K 中的财务报表使用 XBRL 标注；这项标准为每个报告数值附加机器可读名称。EdgarTools 会读取这些标签并组装三张报表，
# 因而可以按行项目名称而非表格位置访问数据。这也是它区别于纯文档下载库的能力。

# %%
financials = company.get_financials()
income = financials.income_statement()
income

# %% [markdown]
# <a id="from-the-rendered-statement-to-a-table"></a>
#
# ### 将渲染的报表转换为表格
#
# 上方显示的是该库在终端或 Notebook 中的输出。`to_dataframe` 会将相同内容作为表格返回，每个报告期占一列，便于下游
# 计算使用。10-K 包含三年的利润表和两年的资产负债表，因此这些列对应各财年的期末日期。

# %%
income_df = income.to_dataframe()
period_cols = [c for c in income_df.columns if c[0].isdigit()]

print(f"Rows: {len(income_df)}")
print(f"Reporting periods: {period_cols}")
income_df[["label", *period_cols]].head(15)

# %% [markdown]
# <a id="the-balance-sheet-and-the-cash-flow-statement"></a>
#
# ### 资产负债表与现金流量表
#
# 两张报表的获取方式相同，返回的结构也一致。它们的行数与利润表不同，因为资产负债表会列出申报人报告的每类资产和负债，
# 而 EdgarTools 也会保留申报中提供的小计行。

# %%
balance_df = financials.balance_sheet().to_dataframe()
cashflow_df = financials.cashflow_statement().to_dataframe()

print(f"Balance sheet rows: {len(balance_df)}")
print(f"Cash flow statement rows: {len(cashflow_df)}")
balance_df[["label", *[c for c in balance_df.columns if c[0].isdigit()]]].head(10)

# %% [markdown]
# <a id="selecting-line-items-by-label"></a>
#
# ### 按标签选择行项目
#
# 读取特定行意味着按申报人使用的标签匹配，但不同申报人的标签并不统一：这里的首行叫 "Net sales"，其他公司可能称为
# "Revenue"、"Total revenues" 或 "Net revenues"。因此，横截面基本面流水线应依据 XBRL 标签而不是行项目标签工作，
# 这正是 [`04_sec_xbrl_fundamentals`](04_sec_xbrl_fundamentals.ipynb) 中 Frames API 的处理方式。

# %%
TOP_AND_BOTTOM_LINE = r"^(net sales|net revenues?|total (net )?revenues?|revenues?|net income)$"
income_df[income_df["label"].str.strip().str.match(TOP_AND_BOTTOM_LINE, case=False, na=False)][
    ["label", *period_cols]
]

# %% [markdown]
# ---
# <a id="part-4-form-4-insider-transactions"></a>
#
# ## 第 4 部分：Form 4 内部人交易
#
# Form 4 记录公司高管、董事或持股超过 10% 的股东所进行的交易，并须在交易后两个工作日内提交。这一时限使该表格具有
# 信息价值：少数披露文件能在事件发生后如此短的时间内公开。EdgarTools 会将 XML 解析为对象，其中
# `common_stock_purchases` 和 `common_stock_sales` 保存相关交易。

# %%
insider_company = Company(INSIDER_TICKER)
form4_filings = insider_company.get_filings(form="4")
print(f"Form 4 filings for {insider_company.name}: {len(form4_filings)}")

# %% [markdown]
# 部分 Form 4 XML 在源文件中就存在格式错误；遇到无法解析的申报时，应记录错误并继续扫描，而不是中止整个过程。下方汇总
# 会在一列中记录解析失败，使读者能够看到该时间窗口内有多少文件可读。

# %%
recent_form4s = form4_filings.head(N_RECENT_FORM4)

records = []
for filing in recent_form4s:
    try:
        form4 = filing.obj()
        records.append(
            {
                "filing_date": str(filing.filing_date),
                "insider": form4.insider_name or "Unknown",
                "n_purchases": len(form4.common_stock_purchases),
                "n_sales": len(form4.common_stock_sales),
                "parse_error": None,
            }
        )
    except Exception as exc:  # noqa: BLE001 - 源文件格式错误不应导致扫描中止。
        records.append(
            {
                "filing_date": str(filing.filing_date),
                "insider": None,
                "n_purchases": None,
                "n_sales": None,
                "parse_error": str(exc)[:80],
            }
        )

insider_summary = pl.DataFrame(records)
insider_summary

# %% [markdown]
# 下面详细展示一份申报中的交易行包含什么：证券、交易日期、股数、交易后剩余持仓、价格和交易代码。扫描结果取该时间窗口内
# 第一份报告卖出的申报。


# %%
def first_filing_with_sales(filings):
    """在 `filings` 中，找出已解析的 Form 4 报告普通股卖出的第一份申报。"""
    for candidate in filings:
        try:
            if len(candidate.obj().common_stock_sales) > 0:
                return candidate
        except Exception:  # noqa: BLE001 - 跳过格式错误的 XML，不向外抛出异常。
            continue
    return None


sale_filing = first_filing_with_sales(recent_form4s)
if sale_filing is None:
    print(f"No sale reported in the {N_RECENT_FORM4} most recent Form 4 filings.")
    sales = None
else:
    form4 = sale_filing.obj()
    print(f"Insider: {form4.insider_name}")
    print(f"Filed: {sale_filing.filing_date}")
    print(f"Issuer: {form4.issuer.name}")
    sales = form4.common_stock_sales
sales

# %% [markdown]
# <a id="reading-the-transaction-code"></a>
#
# ### 解读交易代码
#
# `Code` 列是 SEC 对交易类型的分类，也是判断 Form 4 是否包含信号的关键字段。公开市场买入是内部人用自己的资金作出的
# 决策；股份授予、期权行权或为缴税而扣留股份，则是按数月前既定安排执行的薪酬流程。
#
# | 代码 | 描述 |
# |------|-------------|
# | P | 公开市场买入 |
# | S | 公开市场卖出 |
# | A | 授予或奖励 |
# | M | 期权行权 |
# | G | 赠与 |
# | D | 转让给发行人 |
# | F | 扣留股份用于缴税 |

# %% [markdown]
# ---
# <a id="part-5-form-13f-institutional-holdings"></a>
#
# ## 第 5 部分：Form 13F 机构持仓
#
# 持有超过 1 亿美元合格美国股票的投资管理机构，必须每季度提交 Form 13F 报告持仓。解读这份报告时要注意三项限制：
# 它只披露多头持仓，因此看不到空头；仅涵盖 SEC 列为应申报的证券，即美国上市股票及其交易所交易期权，不包括外国上市
# 证券、现金或大多数债务工具；报告最迟可能在季度结束后 45 天才提交，因此其中列出的持仓可能已经平仓。在这些限制之内，
# 它是大型管理机构持仓的唯一公开记录。
#
# 期权最容易造成误读。每行报告包含 `PutCall` 字段：股票行为空，期权持仓则为 `PUT` 或 `CALL`。期权行报告的是其控制的
# 标的资产价值，而不是股票持仓价值。把两者相加会得到一个并不存在的投资组合，因此在对该数据框做任何计算前，应先查看
# 下方的持仓统计。

# %%
manager = Company(MANAGER_TICKER)
thirteenf_filings = manager.get_filings(form="13F-HR")
latest_13f = thirteenf_filings.latest()
holdings = latest_13f.obj()

reported = pl.from_pandas(holdings.holdings).with_columns(
    pl.col("PutCall").cast(pl.Utf8).fill_null("").str.strip_chars().alias("put_call")
)

print(f"13F-HR filings for {manager.name}: {len(thirteenf_filings)}")
print(f"Report period: {holdings.report_period}")
print(f"Reported value: ${holdings.total_value:,.0f}")
print(f"Positions reported: {holdings.total_holdings}")
print(f"Of which option positions: {(reported['put_call'] != '').sum()}")

# %% [markdown]
# <a id="portfolio-concentration"></a>
#
# ### 投资组合集中度
#
# 将每项持仓表示为已报告股票总价值中的占比，可以看出最大持仓占投资组合多少，这是了解任何管理机构持仓时首先应关注的
# 内容。计算占比前会剔除期权行，因此下方分母是已报告股票持仓的价值，而非申报总值；若管理机构报告了期权，两者就会
# 不同。持仓按发行人汇总，同一公司的不同股份类别只计一次。

# %%
concentration = (
    reported.filter(pl.col("put_call") == "")
    .group_by("Issuer")
    .agg(pl.col("Value").sum())
    .with_columns((pl.col("Value") / pl.col("Value").sum() * 100).alias("pct_portfolio"))
    .sort("pct_portfolio", descending=True)
    .head(N_TOP_HOLDINGS)
)
concentration

# %%
pct = concentration["pct_portfolio"].to_list()
issuers = [name.title() for name in concentration["Issuer"].to_list()]

# 前三大持仓用琥珀色显示，其余持仓用蓝色显示以作对照。
bar_colors = [COLORS["amber"] if i < 3 else COLORS["blue"] for i in range(len(issuers))]

fig = go.Figure(
    go.Bar(
        x=pct,
        y=issuers,
        orientation="h",
        marker_color=bar_colors,
        text=[f"{p:.1f}%" for p in pct],
        textposition="outside",
        cliponaxis=False,  # 防止最大持仓柱外侧的数据标签被裁切
    )
)
fig.update_layout(
    title=dict(
        text="A few issuers account for most of the reported stock value"
        f"<br><sup>{manager.name}, as reported for {holdings.report_period}; "
        f"{N_TOP_HOLDINGS} largest issuers, option positions excluded</sup>",
    ),
    xaxis_title="Share of reported 13F stock value, options excluded (%)",
    xaxis=dict(range=[0, max(pct) * 1.12]),  # 为柱外数据标签留出空间
    yaxis_title="",
    yaxis=dict(autorange="reversed"),  # 将最大持仓放在顶部
    margin=dict(l=160, r=40, t=70, b=55),  # 为较长的发行人名称留出空间
    height=430,
)
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of the ten largest issuers in the reported 13F stock portfolio as a share of its total value, sorted with the largest at the top and the three biggest picked out in amber. The first three bars together take up more of the axis than the remaining seven.",
)

# %% [markdown]
# ---
# <a id="part-6-searching-the-whole-filing-index"></a>
#
# ## 第 6 部分：搜索整个申报索引
#
# 前面的调用都从公司开始。现在改从索引调用 `get_filings`，返回所有申报人提交的指定类型文件，这是筛选最新披露的起点。
# 日期末尾加冒号表示“从该日期开始”。

# %%
recent_10ks = get_filings(form="10-K")
window_start = date.today() - timedelta(days=RECENT_FILING_DAYS)
recent = get_filings(form="10-K", filing_date=f"{window_start}:")

print(f"10-K filings in the current index: {len(recent_10ks)}")
print(f"10-K filings since {window_start}: {len(recent)}")
for filing in recent.head(5):
    print(f"  {filing.filing_date} | {filing.company[:40]}")

# %% [markdown]
# ---
# <a id="part-7-the-filing-document-itself"></a>
#
# ## 第 7 部分：申报文件本身
#
# 解析后的对象底层是一组申报文档，本书后续的 NLP Notebook 会处理其中的文本。申报内容有四种访问方式：
#
# | 调用 | 返回内容 |
# |------|---------|
# | `filing.text()` | 纯文本格式的申报文件 |
# | `filing.html()` | HTML 格式的申报文件 |
# | `filing.open()` | 在浏览器中打开申报文件 |
# | `filing.attachments` | 附件、XBRL 实例文件和模式文件 |
#
# 一份 10-K 可达数十万字符，其中大部分是模板文本。因此，[`14_text_data_extraction`](14_text_data_extraction.ipynb) 会提取
# 指定章节，而不是处理整份文档。

# %%
text_content = latest_10k.text()
print(f"Characters in the filing text: {len(text_content):,}")
print(text_content[:600])

# %%
for i, attachment in enumerate(latest_10k.attachments):
    if i >= 10:
        break
    print(f"{i + 1}. {attachment.document}")

# %% [markdown]
# ---
# <a id="key-takeaways"></a>
#
# ## 核心结论
#
# 1. EDGAR 免费、资料完整，并以 CIK 为键。若流水线按股票代码构建，遇到公司更名时就会失效；按 CIK 构建则不会。
# 2. EdgarTools 返回对象而非文档，因此单家公司分析很快：一次调用即可获取已解析的利润表、Form 4 交易表或 13F 持仓
#    数据框。批量横截面分析是另一类任务，应使用 Frames API 或 SEC 批量档案。
# 3. 财务报表行项目按申报人选择的标签命名，而各申报人的标签并不统一。需要跨公司保持一致时，应使用 XBRL 标签作为键。
# 4. Form 4 的信息价值取决于交易代码，因为该表格中的大部分交易量来自薪酬安排，而非买入或卖出的决策。
# 5. 13F 报告可申报美国证券的多头持仓，且最多可能滞后 45 天。报告不包含空头和外国上市证券；它包含交易所交易期权，
#    期权行记录的是其控制的标的价值，因此计算集中度时必须将其与股票持仓分开。13F 描述的是披露内容，不一定是管理机构
#    当前实际持有的资产。
# 6. 每份申报都有两个日期，但回测只能使用申报日期作为 as-of 时间戳。
