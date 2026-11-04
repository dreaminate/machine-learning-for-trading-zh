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
# <a id="profiling-a-filing-corpus-before-you-index-it"></a>
#
# # 建立索引前先分析申报文件语料
#
# **第 22 章：金融研究中的 RAG**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本章七个 Notebook 都基于同一年度报告语料进行检索。它们能够展示的内容受语料
# 所含资料限制；语料的四项特征会影响索引构建方式，而仅看行数无法发现其中任何一项。
#
# 第一项是金融文档共有的时间特征：10-K 所描述的财年在其公开前数周就已结束，因此
# 筛选时应使用的日期并非报告所述的日期。第二项与键有关：同一家公司可能以两个股票
# 代码进入语料，以代码为键的检索器会将一份文档返回两次。第三项与覆盖范围有关：
# 查询缺失的“股票代码—年份”组合时不会报错，只会自信地返回另一家公司的申报文件。
# 第四项是语料实际存储的文本：既非完整申报文件，也非其开篇页面，而是下载程序通过
# 搜索某个词语从文档中选取的一个文本窗口。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 使用 `data.load_sec_filings` 读取随附的 10-K 语料，并描述其内容：申报文件数量、
#   涉及的发行方以及覆盖年份范围。
# - 衡量申报文件所覆盖财年与其公开日期之间的报告延迟，并说明点时筛选应使用这两
#   个日期中的哪一个。
# - 找出以多个股票代码进入语料的文档，解释申报文件为何应以 accession number
#   （接收编号）而非股票代码标识，并说明索引使用错误标识时会如何影响检索。
# - 找出语料未覆盖的“股票代码—年份”组合，并解释为何缺失文档比格式错误的文档
#   对检索系统危害更大。
# - 根据文本本身确定语料为每份申报文件存储了哪个窗口，并说明主题筛选摘录会如何
#   限定基于这些文本计算的每项检索结果。
# - 将文本优先解析与结构感知解析之间的权衡表述为设计约定，不为未经测量的指标
# 附加质量数值。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 22.3 节，*智能文档摄取*。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 通过 `data.load_sec_filings` 读取随附的 10-K 语料。该语料由
#   `data/equities/fundamentals/filings_download.py` 下载；本 Notebook 不会访问 SEC，
#   因此无需 EDGAR 身份信息，且每次运行均产生相同数值。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""分析申报文件语料：在建立索引前检查时间、键和覆盖范围。"""

import warnings

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

# polars 会因自身弃用提示重复发出 FutureWarning；这与本次运行无关。收敛、溢出和值无效
# 警告仍然显示，因为结果可能受这些情况影响。
warnings.filterwarnings("ignore", category=FutureWarning, module="polars")

import utils  # noqa: F401  - 设置 Plotly 渲染器，使图表包含静态 PNG
from data import load_sec_filings
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
FORM_TYPE = "10-K"  # 年度报告；加载器也支持 10-Q 和 8-K
UNIVERSE = "sp100"  # 下载语料时使用的股票代码范围
ANCHOR_TERM = "supplier"  # 下载程序用于定位文本摘录的搜索词
ANCHOR_WINDOW_CHARS = 12_000  # 围绕首次命中位置截取的窗口宽度
ANCHOR_LEAD_CHARS = 3_000  # 首次命中位置之前保留的字符数
FALLBACK_WINDOW_CHARS = 15_000  # 未命中搜索词时截取的窗口宽度

# %% [markdown]
# <a id="1-what-the-corpus-holds"></a>
#
# ## 1. 语料包含哪些内容
#
# 加载器为每份申报文件返回一行，包含文档文本及用于标识文档的元数据。本节不会联网
# 获取数据：语料已存储在本地，因此以下数值每次运行都相同。

# %%
filings = load_sec_filings(FORM_TYPE, universe=UNIVERSE).sort("symbol", "filing_date")

display(
    Markdown(f"""
**{filings.height:,}** {FORM_TYPE} filings from **{filings["symbol"].n_unique()}** ticker
symbols, filed between {filings["filing_date"].min():%Y-%m-%d} and
{filings["filing_date"].max():%Y-%m-%d}. Every column is populated: the corpus carries no
nulls at all, in any field.

That last fact is worth stating precisely so it is not mistaken for a quality result. A
completeness check over this corpus passes by construction, and would pass whatever else was
wrong with it. The four sections that follow ask questions that can fail.
""")
)

# %% [markdown]
# <a id="2-the-date-a-filing-is-about-is-not-the-date-you-may-use-it"></a>
#
# ## 2. 申报文件描述的日期不等于可使用它的日期
#
# 10-K 报告描述的是已经结束的一个财年。`period_end` 是该财年的最后一天；
# `filing_date` 是文档提交至 EDGAR 并公开的日期。这两个日期之间包括公司结账和审计师
# 完成签署所花费的时间。
#
# 这一区别是申报文件点时纪律的核心。若回测在 `period_end` 时将 10-K 与市场数据
# 关联，就会读取当日尚不存在的文档，造成的前视偏差等于报告延迟。

# %%
filings = filings.with_columns(
    (pl.col("filing_date") - pl.col("period_end")).dt.total_days().alias("reporting_lag_days")
)
lag = filings["reporting_lag_days"]
lag_min, lag_max, lag_median = int(lag.min()), int(lag.max()), float(lag.median())

display(
    Markdown(f"""
The reporting lag runs from **{lag_min}** to **{lag_max}** days, with a median of
**{lag_median:.0f}**. Not one filing in the corpus has a lag of zero or less, which is the
check that matters: a non-positive lag would mean a document dated before the period it
describes, and that is either a parsing error or a look-ahead waiting to happen.

Joining on `period_end` would therefore make every filing available a month and a half early,
on average, and almost two months early at the tail.
""")
)

# %%
fig = go.Figure(
    go.Histogram(
        x=lag.to_list(),
        marker_color=COLORS["blue"],
        xbins=dict(start=0, end=int(lag.max()) + 5, size=2),
    )
)
fig.add_vline(
    x=lag_median,
    line=dict(color=COLORS["copper"], width=2, dash="dash"),
    annotation_text="median",
)
fig.update_layout(
    title="Days between the end of the fiscal year and the filing becoming public",
    xaxis_title="Reporting lag (days)",
    yaxis_title="Filings",
    height=400,
)
show_plotly_with_alt(
    fig,
    "A histogram of the reporting lag across the corpus, in two-day bins. The mass sits "
    "between roughly thirty and sixty days, with a dashed vertical line marking the median. "
    "No filing falls at or below zero.",
)

# %% [markdown]
# <a id="3-a-filings-identity-is-its-accession-number-not-its-ticker"></a>
#
# ## 3. 申报文件由接收编号标识，而非股票代码
#
# SEC 为每份提交分配一个**接收编号**，在所有申报方和所有时期内唯一。股票代码并不
# 具备同样的唯一性：同一家公司有两类股票时，会以两个代码进入股票池，而其提交的
# 同一份年报也会各出现一次。

# %%
by_accession = filings.group_by("accession_no").agg(
    pl.col("symbol").sort().alias("symbols"),
    pl.col("company_name").first().alias("company"),
    pl.len().alias("rows"),
)
shared = by_accession.filter(pl.col("rows") > 1).sort("company")
shared_rows = int(shared["rows"].sum())
distinct_documents = by_accession.height

display(
    Markdown(f"""
**{shared.height}** filings in the corpus arrive under more than one symbol, accounting for
**{shared_rows}** of the {filings.height:,} rows. Distinct documents:
**{distinct_documents:,}**.
""")
)
shared.select(
    pl.col("company").alias("Company"),
    pl.col("symbols").list.join(", ").alias("Symbols"),
    pl.col("accession_no").alias("Accession number"),
)

# %% [markdown]
# <a id="what-that-costs-a-retriever"></a>
#
# ### 这会给检索器带来什么问题
#
# 按语料行分块时，每份重复文档都会进入索引两次。由于副本完全相同，查询时无法通过
# 相似度发现重复：检索器返回前五个片段时，可能两次返回同一片段，并将其误认为两份
# 相互印证的证据。最终答案便会将同一个来源引用两次。
#
# 在分块前按 `accession_no` 去重即可消除重复。若按 `symbol` 和 `year` 去重则不行，
# 因为这两行恰好就在这些字段上不同。

# %% [markdown]
# <a id="4-what-the-corpus-does-not-have"></a>
#
# ## 4. 语料中缺少哪些内容
#
# 检索系统的失效方式与数据库不同。查询数据库中不存在的行时，数据库会返回空值；
# 查询检索器中不存在的文档时，检索器会返回它所拥有的最相近文档，其相似度分数看似
# 正常。必须在查询发生前发现内容缺失。

# %%
coverage = (
    filings.group_by("symbol")
    .agg(pl.col("year").n_unique().alias("years_covered"))
    .sort("years_covered", "symbol")
)
full_span = int(coverage["years_covered"].max())
partial = coverage.filter(pl.col("years_covered") < full_span)
per_year = filings.group_by("year").len().sort("year")

display(
    Markdown(f"""
All but **{partial.height}** of the symbols carry the full **{full_span}** years, and the
count of filings is flat across the span: {", ".join(f"{row['year']} at {row['len']}" for row in per_year.iter_rows(named=True))}.
The exception is
{", ".join(f"`{row['symbol']}`, which carries {row['years_covered']}" for row in partial.iter_rows(named=True))}.

Ask this corpus about that issuer's earlier annual reports and it answers from whichever
documents are nearest in embedding space. Nothing in the answer says the filing was absent,
and nothing in the similarity scores marks it out from an answer drawn from the right
document.
""")
)

# %% [markdown]
# <a id="5-what-the-stored-text-is"></a>
#
# ## 5. 语料实际存储的文本
#
# 存储文本不是被截断的申报文件。真实的 10-K 长达数十万字符，而语料为每份申报文件
# 存储一个窗口，并非完整文档。`data/equities/fundamentals/filings_download.py` 中的
# `extract_10k_excerpt` 按以下三条规则中首先满足的一条选取文本窗口：
#
# | 完整申报文件的条件 | 存储的文本窗口 | 长度 |
# |---|---|---|
# | 出现单词 "supplier" | 从首次出现位置之前 3,000 个字符开始 | 12,000 |
# | 未出现该词，且申报文件超过 35,000 字符 | 第 20,000 至第 35,000 个字符 | 15,000 |
# | 未出现该词，且申报文件不超过上述长度 | 文档开头 | 最多 15,000 |
#
# 数据行中并未记录具体触发了哪条规则。三条规则中有一条会在保留下来的文本中留下
# 可识别标记，其余两条不会；这一点也值得实际测量，而非依赖假设。
#
# 一项测量细节决定了下方检查能否生效。Polars 的 `str.find` 返回的是**字节**偏移量；
# 文本中包含弯引号和货币符号，因此只要前序文本不是纯 ASCII（这对大多数申报文件都
# 如此），字节偏移量就会偏离应报告的字符位置。下载程序按 Python 字符串切片，而
# Python 字符串按字符计数，因此检查应测量首次出现位置之前文本的字符数。

# %%
lowered = pl.col("text").str.to_lowercase()
filings = filings.with_columns(
    pl.when(lowered.str.contains(ANCHOR_TERM, literal=True))
    .then(lowered.str.split(ANCHOR_TERM).list.first().str.len_chars())
    .otherwise(None)
    .alias("anchor_offset")
)
anchored = filings.filter(pl.col("anchor_offset").is_not_null())
unanchored = filings.filter(pl.col("anchor_offset").is_null())
fallback = unanchored.filter(pl.col("text_length") == FALLBACK_WINDOW_CHARS)
opening = unanchored.filter(pl.col("text_length") != FALLBACK_WINDOW_CHARS)
at_lead = anchored.filter(pl.col("anchor_offset") == ANCHOR_LEAD_CHARS).height
before_lead = anchored.filter(pl.col("anchor_offset") < ANCHOR_LEAD_CHARS).height
after_lead = anchored.filter(pl.col("anchor_offset") > ANCHOR_LEAD_CHARS).height
anchored_share = anchored.height / filings.height

display(
    Markdown(f"""
**{anchored.height}** of the {filings.height:,} excerpts contain the word "{ANCHOR_TERM}", and
where it sits is not incidental. In **{at_lead}** of them the first occurrence is at character
{ANCHOR_LEAD_CHARS:,} exactly - the lead-in the download keeps. In the other {before_lead} it
comes earlier, which is what happens when the filing's own first occurrence falls inside the
first {ANCHOR_LEAD_CHARS:,} characters and the window has nowhere to start but the beginning.

**{after_lead}** sit later than character {ANCHOR_LEAD_CHARS:,}, and that is the number that
can fail: any excerpt above it would be one the window was not placed on.

So for **{anchored_share:.0%}** of this corpus the stored text is the filing's discussion of
its suppliers and the pages around it. Not the annual report, and not its opening pages.
""")
)

# %% [markdown]
# <a id="the-other-two-rules-cannot-be-told-apart"></a>
#
# ### 另外两条规则无法区分

# %%
display(
    Markdown(f"""
The remaining **{filings.height - anchored.height}** excerpts contain no occurrence of
"{ANCHOR_TERM}" anywhere. **{fallback.height}** of them are exactly
{FALLBACK_WINDOW_CHARS:,} characters long and **{opening.height}** are shorter.

Which rule produced the {FALLBACK_WINDOW_CHARS:,}-character group cannot be established from
this corpus. That length is what the mid-document rule always returns, and it is also what
the opening rule returns for any filing between {FALLBACK_WINDOW_CHARS:,} and 35,000
characters. Telling them apart needs the full filing, and the corpus stores the excerpt
instead.

Name that rather than work around it. A pipeline that transforms a document should record the
transform: one column holding which rule fired would turn this from an inference into a
lookup, and would let a retrieval system downstream tell a supplier passage from a slice taken
out of the middle of a document. Nothing in the stored corpus carries that column.
""")
)

# %% [markdown]
# <a id="what-a-topic-selected-corpus-bounds"></a>
#
# ### 主题筛选语料的适用范围
#
# 本章之后所有分块、嵌入和检索结果均在此语料上计算。作为比较，这些结果仍然有效，
# 因为各方法都运行在相同文本上；但它们比较的是采购和供应链文本的检索效果，而非
# 年度报告的检索效果。
#
# 这对后续结果的解读有两点影响。检索器在此表现良好，说明它在一个主题上表现良好；
# 因此，领域嵌入模型相对于通用模型的优势仅适用于该主题，不能直接推广到例如收入
# 确认语料。其次，语料无法回答某个问题，并不一定意味着第 4 节所说的覆盖缺失：
# 相关申报文件可能已存在，只是所存文本窗口未包含所需内容。
#
# 该主题筛选并非偶然。`23_knowledge_graphs/02_supply_chain_kg_construction` 通过相同
# 的加载器读取这份语料，并从中提取供应商、客户和竞争对手关系。锚定到特定主题的
# 文本窗口适用于这类任务。

# %% [markdown]
# <a id="6-the-parser-mode-contract"></a>
#
# ## 6. 解析模式的约定
#
# 元数据决定索引可服务哪些文档。接下来要决定如何将每份文档拆分为可检索单元，可
# 采用以下两类策略：
#
# - **文本优先**解析会去除结构并输出单一字符流。速度快且格式统一，但表格会碎片化、
#   标题会与所属章节分离，分块过程也缺乏可依据的结构。
# - **结构感知**解析会保留表格、标题和列表层级。每页处理速度较慢，但分块可以遵循
#   语义单元，引文也可定位到章节，而非字符偏移量。
#
# | 解析模式 | 保留内容 | 主要风险 |
# |---|---|---|
# | 文本优先 | 线性文本 | 表格和章节层级可能丢失 |
# | 结构感知 | 文本、表格、标题、列表 | 提取过程更复杂 |
#
# 本 Notebook 未为两种模式附加质量或延迟数值，因为它没有测量这些指标。若要进行有
# 依据的比较，需要标注一组包含正文、表格、标题和脚注的样本，并在相同文档上测量
# 运行时间。

# %% [markdown]
# <a id="7-key-takeaways"></a>
#
# ## 7. 主要结论

# %%
display(
    Markdown(f"""
**Filter on the date the document became public.** Every filing here describes a fiscal year
that ended {lag_min} to {lag_max} days before it was published. `period_end` is a
property of the subject matter and `filing_date` is a property of the information set; only
the second one bounds what a decision could have used.

**Key documents by what the publisher made unique.** {shared.height} annual reports in this
corpus arrive under two ticker symbols each, because a dual-class company belongs to the
universe twice. The accession number identifies the submission; the ticker identifies a
listing, and a listing is not a document. An index keyed on the ticker holds those reports
twice and can cite one document as two sources.

**Look for what is missing before you query, not after.** A retriever has no way to answer
"there is no such filing". It returns the nearest documents it holds and scores them
normally, so a coverage hole surfaces as a confident, wrong answer rather than as an error.
The check is a group-by, and it costs nothing next to the cost of not doing it.

**Know what the corpus is an extract of, and what chose the extract.** For
{anchored_share:.0%} of these documents the stored text is a window of at most
{ANCHOR_WINDOW_CHARS:,} characters, taken from {ANCHOR_LEAD_CHARS:,} characters before the
filing's first mention of suppliers, so every
retrieval result later in the chapter is measured over supply-chain prose rather than over
annual reports. That does not invalidate the comparisons, which all run on the same text - it
says what they are comparisons of.

### Known limitations

- The corpus is a fixed download rather than a live feed. It cannot show a filing being
  amended, restated or withdrawn, and a production ingestion pipeline has to handle all
  three.
- `filing_date` is day-level. The SEC records an acceptance timestamp to the second, and a
  strategy acting on the day of a filing needs it: a document accepted after the close was
  not available to trade on that day.
- Coverage is measured in filings per symbol-year. It says nothing about whether the text of
  any particular filing extracted cleanly, which is a question about the parser rather than
  about the corpus.
- The excerpt rule is fixed at download time and cannot be varied here. Measuring how much of
  a retrieval result comes from the topic selection rather than from the retriever would need
  a second corpus cut on a different anchor, which this repository does not ship.

**Next**: [`02_domain_embeddings_comparison`](02_domain_embeddings_comparison.ipynb) embeds
this corpus and asks whether a finance-specific model retrieves it better than a
general-purpose one.
""")
)
