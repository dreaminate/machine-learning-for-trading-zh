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
# # EdgarTools：交互式 SEC 申报文件分析
#
# **第 4 章：基本面与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：§4.2 实体解析与映射
#
# ## 目的
#
# 演示如何用 EdgarTools 查询 SEC EDGAR：按公司检索 filing、读取 XBRL 财务报表，
# 并解析 Form 4 和 13F 的结构化对象。本 Notebook 面向交互式研究，不构建批量
# point-in-time 数据管线。
#
# ## 学习目标
#
# - 按 ticker、CIK 或名称查询公司；
# - 按 form type 和 filing date 筛选 SEC filing；
# - 读取 XBRL income statement、balance sheet 和 cash flow statement；
# - 检查 Form 4 insider transaction；
# - 检查 13F institutional holding。
#
# ## 相关 Notebook
#
# - [`03_sec_form4_insider_transactions`](03_sec_form4_insider_transactions.ipynb)：Form 4 XML；
# - [`04_sec_xbrl_fundamentals`](04_sec_xbrl_fundamentals.ipynb)：XBRL Frames API 横截面数据。
#
# ## 适用范围
#
# | 任务 | 建议接口 |
# |------|----------|
# | 单家公司交互式检查 | EdgarTools |
# | 财务报表对象提取 | EdgarTools |
# | Form 4/13F 结构化解析 | EdgarTools |
# | 大批量 filing 下载 | 使用专门的批量下载流程 |
# | 跨公司 XBRL 指标横截面 | SEC XBRL Frames API |
#
# ## Point-in-Time 提醒
#
# 回测和训练集应以 `filing_date` 或更严格的公开可得时间为 as-of timestamp，不能用
# `period_end` 代替。会计期间结束日只说明报表覆盖区间，不表示市场当时已经看到数据。

# %%
"""用 EdgarTools 交互式检查 SEC filing、财务报表与 insider transaction。"""

import os
import warnings

warnings.filterwarnings("ignore")


import polars as pl

# %% tags=["parameters"]
# 本 Notebook 无可调参数；保留 parameters cell 供 CI 使用。
# %%
from edgar import Company, find, get_filings, set_identity

# SEC 要求每次请求都提供真实 User-Agent（姓名和邮箱），并会阻止占位地址。请在环境中
# 设置 `EDGAR_IDENTITY`，例如：
# `export EDGAR_IDENTITY="Jane Doe jane@example.org"`。
edgar_identity = os.environ.get("EDGAR_IDENTITY")
if not edgar_identity:
    raise RuntimeError(
        "EDGAR_IDENTITY environment variable is not set. The SEC requires a "
        "real User-Agent (name + email) for every EDGAR request and blocks "
        "placeholder addresses. Set it before running this notebook, e.g. "
        '`export EDGAR_IDENTITY="Jane Doe jane@example.org"`.'
    )
set_identity(edgar_identity)

print("EdgarTools loaded.")

# %% [markdown]
# ---
# ## 第 1 部分：公司查询
#
# EdgarTools 提供多种查找公司的方式：
# - 按 ticker symbol 查询，最常用
# - 按 CIK 查询，即 SEC Central Index Key
# - 按搜索词查询

# %%
# 按 ticker 查询。
apple = Company("AAPL")

print(f"=== {apple.name} ===")
print(f"CIK: {apple.cik}")
print(f"Tickers: {apple.tickers}")
print(f"SIC Code: {apple.sic}")

# %%
# 按 CIK 查询，可带或不带前导零。
tesla_by_cik = Company("1318605")
print(f"Tesla by CIK: {tesla_by_cik.name}")

# 带前导零的 CIK。
tesla_padded = Company("0001318605")
print(f"Tesla padded: {tesla_padded.name}")

# %%
# 按公司名称搜索。
results = find("Microsoft")
results

# %% [markdown]
# ---
# ## 2. 获取申报文件
#
# `get_filings()` 返回可继续按 form type、日期范围筛选的集合。

# %%
# 获取 Apple 的 filing 集合。
all_filings = apple.get_filings()
print(f"Total Apple filings: {len(all_filings)}")

# %%
# 按 form type 筛选。
annual_reports = apple.get_filings(form="10-K")
quarterly_reports = apple.get_filings(form="10-Q")
eightks = apple.get_filings(form="8-K")

print(f"10-K filings: {len(annual_reports)}")
print(f"10-Q filings: {len(quarterly_reports)}")
print(f"8-K filings: {len(eightks)}")

# %%
# 取得最新 10-K。
latest_10k = annual_reports.latest()

print("=== Latest 10-K ===")
print(f"Filing Date: {latest_10k.filing_date}")
print(f"Accession Number: {latest_10k.accession_no}")
print(f"Is XBRL: {latest_10k.is_xbrl}")

# %%
# 一次查询多个 form type。
insider_forms = apple.get_filings(form=["3", "4", "5"])
print(f"Insider filings (Forms 3, 4, 5): {len(insider_forms)}")

# %% [markdown]
# ---
# ## 3. 从 XBRL 读取财务报表
#
# EdgarTools 解析 XBRL 数据，可以直接访问财务报表。这是它区别于其他 SEC 工具库的
# 主要特点。

# %%
# 从公司对象读取最新 10-K 对应的财务报表。
financials = apple.get_financials()
financials

# %% [markdown]
# ### 3.1 利润表

# %%
# 获取利润表。
income = financials.income_statement()
income

# %%
# 转为宽表 DataFrame，每个期间一列。
income_df = income.to_dataframe()
date_cols = [c for c in income_df.columns if c[0].isdigit()]

print(f"Shape: {income_df.shape}")
print(f"Period columns: {date_cols}")
income_df[["label", *date_cols]].head(15)

# %% [markdown]
# ### 3.2 资产负债表

# %%
# 获取资产负债表。
balance = financials.balance_sheet()
balance

# %%
balance_df = balance.to_dataframe()
print(f"Balance sheet rows: {len(balance_df)}")

# %% [markdown]
# ### 3.3 现金流量表

# %%
# 获取现金流量表。
cashflow = financials.cashflow_statement()
cashflow

# %% [markdown]
# ### 3.4 处理报表数据
#
# 转成 DataFrame 后可以筛选行项目、做期间比较，再构造明确口径的财务比率。

# %%
# 按 label 筛选示例行项目；正式流程应优先使用稳定 concept 标识。
income_df = income.to_dataframe()
date_cols = [c for c in income_df.columns if c[0].isdigit()]

key_items = income_df[income_df["label"].str.contains("Revenue|Net income", case=False, na=False)]
key_items[["label", *date_cols]]

# %% [markdown]
# ---
# ## 4. Form 4 内部人交易
#
# Form 4 披露 insider 的证券交易。EdgarTools 将 XML 解析为结构化对象。

# %%
# 获取 Tesla 的 Form 4。
tesla = Company("TSLA")
form4_filings = tesla.get_filings(form="4")
print(f"Tesla Form 4 filings: {len(form4_filings)}")

# %%
# 将最近 10 份 Form 4 汇总为 tidy DataFrame。若源 XML 无法解析，记录错误而不中断批次。
recent_form4s = form4_filings.head(10)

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
    except Exception as exc:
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


# %%
# 详细检查窗口内第一份含股票出售记录的 Form 4。使用保护逻辑解析，避免格式错误的 XML
# 中止该单元，同时处理近期窗口内没有 Form 4 股票出售记录的情况。
def _has_sales(f):
    try:
        return len(f.obj().common_stock_sales) > 0
    except Exception:
        return False


sale_filing = next((f for f in recent_form4s if _has_sales(f)), None)
if sale_filing is None:
    print("No Form 4 with stock sales found in the recent window.")
    form4 = None
else:
    form4 = sale_filing.obj()
    print(f"{form4.insider_name} — {sale_filing.filing_date}")
    print(f"Issuer: {form4.issuer}")
form4.common_stock_sales if form4 is not None else None

# %% [markdown]
# ### 4.1 Form 4 交易代码
#
# | Code | 含义 |
# |------|------|
# | P | 公开市场买入 |
# | S | 公开市场卖出 |
# | A | 授予或奖励 |
# | M | 行权 |
# | G | 赠与 |
# | D | 向发行人处置 |
# | F | 以证券支付税款 |

# %% [markdown]
# ---
# ## 5. 13F 机构持仓
#
# Form 13F-HR 报告持有 1 亿美元以上合格证券的机构投资管理人的季度持仓。

# %%
# 获取 Berkshire Hathaway 的 13F-HR。
berkshire = Company("BRK-A")
thirteenf_filings = berkshire.get_filings(form="13F-HR")
print(f"Berkshire 13F-HR filings: {len(thirteenf_filings)}")

# %%
# 解析最新一份 13F。
latest_13f = thirteenf_filings.latest()
holdings = latest_13f.obj()

print("=== Berkshire Hathaway Holdings ===")
print(f"Report Period: {holdings.report_period}")
print(f"Total Value: ${holdings.total_value:,.0f}")
print(f"Number of Holdings: {holdings.total_holdings}")

# %%
# 按申报市值查看前 20 个持仓。
holdings_df = holdings.holdings
top_holdings = holdings_df.nlargest(20, "Value")[["Issuer", "Class", "Value", "SharesPrnAmount"]]
top_holdings

# %%
# 计算各持仓占本份 13F 申报总市值的比例。
holdings_pl = pl.from_pandas(holdings_df).with_columns(
    (pl.col("Value") / pl.col("Value").sum() * 100).alias("pct_portfolio")
)
holdings_pl.select(["Issuer", "Value", "pct_portfolio"]).head(10)

# %% [markdown]
# ---
# ## 6. 全市场申报文件搜索
#
# 在全部 SEC filer 中按 form type 检索近期 filing。

# %%
# 获取近期 10-K。
recent_10ks = get_filings(form="10-K")
print(f"Recent 10-K filings available: {len(recent_10ks)}")

# %%
# 按 filing date 筛选。
from datetime import date, timedelta

one_week_ago = date.today() - timedelta(days=7)
recent = get_filings(form="10-K", filing_date=f"{one_week_ago}:")
print(f"10-K filings in last week: {len(recent)}")

# 显示部分结果。
for filing in recent.head(5):
    print(f"{filing.filing_date} | {filing.company[:40]}")

# %% [markdown]
# ---
# ## 7. 访问申报文件原文
#
# 除结构化对象外，也可以读取 filing 的 text、HTML 和 attachment。

# %%
# 获取最新 10-K 对象。
filing = apple.get_filings(form="10-K").latest()

# 常用内容接口。
print("=== Filing Content Methods ===")
print("filing.text()     - Plain text content")
print("filing.html()     - HTML content")
print("filing.open()     - Open in browser")
print("filing.attachments - List of attachments")

# %%
# 读取纯文本节选。
text_content = filing.text()
print(f"\n=== 10-K Text Excerpt ({len(text_content):,} chars total) ===")
print(text_content[:1000])

# %%
# 列出 attachment。
print("\n=== Filing Attachments ===")
for i, attachment in enumerate(filing.attachments):
    if i >= 10:
        break
    print(f"{i + 1}. {attachment.document}")

# %% [markdown]
# ---
# ## 核心结论
#
# 1. EdgarTools 用 Python 风格的接口封装 SEC EDGAR REST API，包括公司、申报、解析后的
#    XBRL 报表，以及结构化 Form 4 / 13F 对象。
# 2. 该库适合交互式单公司工作流。一份 10-K 可直接返回三年的利润表、资产负债表和现金流量表，
#    结果为可分析的 DataFrame。
# 3. Form 4 和 13F 申报提供 `common_stock_purchases`、`common_stock_sales`，以及适合组合集中度
#    分析的 `holdings` DataFrame。在此快照中，Berkshire 前三大持仓 Apple、American Express、
#    Coca-Cola 约占申报价值的 51%，前四大持仓超过 60%。
# 4. Form 4 内部人交易 XML 解析见
#    [`03_sec_form4_insider_transactions`](03_sec_form4_insider_transactions.ipynb)；跨公司 XBRL
#    基本面数据使用 Frames API，见 [`04_sec_xbrl_fundamentals`](04_sec_xbrl_fundamentals.ipynb)。
# 5. **PIT 提醒**：回测数据必须以 `filing_date` 而不是 `period_end` 为键。EdgarTools 同时提供
#    两者，as-of 时间戳应使用前者。
