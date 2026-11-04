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
# <a id="text-data-extraction-structuring-unstructured-financial-documents"></a>
#
# # 文本数据抽取：将非结构化金融文档转化为结构化数据
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.5 节（使用文本数据构建 NLP 特征）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 一份年度报告约有 25 万个字符，而模型可能只需要其中二十分之一。美国证券交易委员会规定了 10-K 必须包含哪些内容，并为
# 各部分编号，因此文档具有结构；但它没有解析器可依赖的标记，因为编号会出现在目录、正文交叉引用以及实际章节标题中，而申报者
# 还可以自行选择排版方式。
#
# 本 Notebook 的全部工作，就是在数千份文件中可靠地从申报文本定位到具体章节。本书后续的所有工作——情绪评分、主题模型、
# 嵌入——都假设这一步已经正确完成；其失效方式却很隐蔽：若抽取器返回的是目录条目而非章节正文，结果只是一段看起来合理的
# 短文本。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 说出研究流程通常需要 10-K 中的哪些项目，并指出 10-Q 中相同内容位于何处。
# - 从申报文件中移除 HTML，同时保留后续步骤需要的段落边界。
# - 当某个项目编号在文档中多次出现时定位章节边界，并解释为什么第一次匹配不正确。
# - 检查抽取可能出现的两种失败：没有返回内容，或越过章节末尾；报告失败率，而不是假设抽取成功。
# - 衡量连续两份申报之间某一章节的变化程度，为第 10 章的变化检测信号提供输入。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# 本 Notebook 会从 EDGAR 读取实时申报，因此需要填写身份信息 `User-Agent`。它不是 API 密钥，也无需注册：启动 Jupyter 前，在
# `EDGAR_IDENTITY` 行填写你自己的姓名和邮箱；该行位于仓库根目录的 `.env` 文件中。
#
# ```
# EDGAR_IDENTITY=Jane Doe jane@example.org
# ```
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **相关内容**：[`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)（通过库获取申报文件）
# - **下游**：`10_text_feature_engineering/09_filing_text_signals.py`（基于申报文本构建的信号）
#
# <a id="key-concepts"></a>
#
# ## 核心概念
#
# - **10-K**：年度报告，每年提交一次，是内容最完整的叙述性披露文件。
# - **10-Q**：季度报告，篇幅较短，内容相似，但项目编号不同。
# - **Item 1A, Risk Factors**：管理层必须披露的风险，是现代申报中篇幅最大的叙述部分，也是被挖掘最多的部分。
# - **Item 7, Management's Discussion and Analysis**：管理层用自己的语言说明本期经营结果。
# - **Accession number**：SEC 分配给申报文件的标识符，唯一且永久，适合作为文本数据的主键。

# %%
"""文本数据抽取：从 SEC 申报文件中提取并结构化对 NLP 分析有价值的文本块。"""

import os
import re
import warnings

# EdgarTools 重新导出了三个旧版 HTML 辅助函数，导入时每个都会触发 DeprecationWarning。
# 每次都是相同的三个警告，与申报内容无关。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="edgar")

import plotly.express as px
import polars as pl
from bs4 import BeautifulSoup
from edgar import Company, set_identity

from utils.paths import get_output_dir
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 公司和表格类型决定读取哪些申报。会获取同一表格类型的连续两份申报，因为第二份才能用于第 6 部分的变化测量；单份申报可以
# 抽取，但无法比较。

# %% tags=["parameters"]
TICKER = "AAPL"  # 任何拥有较长 10-K 历史的申报者都适用
FORM = "10-K"  # 切换为 "10-Q" 可检验季度报告的项目编号
N_FILINGS = 2  # 读取连续两份申报，先取最新的一份
MIN_SECTION_WORDS = 100  # 抽取结果短于此值时视为失败
MAX_SECTION_WORDS = 50_000  # 长于此值时视为越过章节边界

# %%
OUTPUT_DIR = get_output_dir(4, "sec_text")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="1-what-a-filing-is-made-of"></a>
#
# ## 1. 申报文件的组成
#
# 10-K 是一组编号项目，各项目的含义由法规规定。其中三个项目包含了研究流程几乎所需的全部叙述性内容。
#
# | 项目 | 章节 | 内容 |
# |------|---------|---------------|
# | 1 | Business | 公司业务、业务板块和市场 |
# | 1A | Risk Factors | 管理层必须披露的风险 |
# | 7 | Management's Discussion and Analysis | 管理层对本期经营结果的说明 |
# | 7A | Quantitative and Qualitative Disclosures | 市场风险敞口 |
# | 8 | Financial Statements | 经审计的财务报表 |
#
# 项目编号**因表格类型而异**，这是抽取结果悄然为空最常见的原因。10-Q 的管理层讨论位于 Part I 的 Item 2，而非 Item 7；
# 风险因素若有更新，则位于 Part II 的 Item 1A。若抽取器硬编码 10-K 编号，在 10-Q 上就会什么也不返回，而且不会说明原因。

# %%
SECTIONS = {
    "10-K": {
        "business": {
            "starts": [r"^\s*ITEM\s*1\.?\s*[-–—]?\s*BUSINESS"],
            "ends": [r"^\s*ITEM\s*1A\b", r"^\s*ITEM\s*2\b"],
        },
        "risk_factors": {
            "starts": [r"^\s*ITEM\s*1A\.?\s*[-–—]?\s*RISK\s*FACTORS"],
            "ends": [r"^\s*ITEM\s*1B\b", r"^\s*ITEM\s*2\b"],
        },
        "mda": {
            # 申报者会在 "Management's" 中使用直撇号和弯撇号两种写法。
            "starts": [r"^\s*ITEM\s*7\.?\s*[-–—]?\s*MANAGEMENT(?:'|’)?S?\s*DISCUSSION"],
            "ends": [r"^\s*ITEM\s*7A\b", r"^\s*ITEM\s*8\b"],
        },
    },
    "10-Q": {
        "risk_factors": {
            "starts": [r"^\s*ITEM\s*1A\.?\s*[-–—]?\s*RISK\s*FACTORS"],
            "ends": [r"^\s*ITEM\s*1B\b", r"^\s*ITEM\s*2\b"],
            "after": r"PART\s*II",
        },
        "mda": {
            "starts": [r"^\s*ITEM\s*2\.?\s*[-–—]?\s*MANAGEMENT(?:'|’)?S?\s*DISCUSSION"],
            "ends": [r"^\s*ITEM\s*3\b"],
        },
    },
}
FLAGS = re.IGNORECASE | re.MULTILINE | re.DOTALL

# %% [markdown]
# <a id="2-the-filings"></a>
#
# ## 2. 申报文件
#
# EDGAR 要求每个请求标明发送者身份，并会拒绝占位地址。文件获取是只读的，且受该库的频率限制。

# %%
identity = os.environ.get("EDGAR_IDENTITY")
if not identity:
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
set_identity(identity)

# `amendments=False` 会将 10-K/A 排除在列表之外。更正申报覆盖的是原申报已经覆盖的时期，
# 而且往往完全省略叙述性项目；如果不进行此筛选，
# 选出的两份连续申报可能其实对应同一个报告期。
filings = Company(TICKER).get_filings(form=FORM, amendments=False)[:N_FILINGS]
documents = [
    {
        "cik": filing.cik,
        "company_name": filing.company,
        "accession_no": filing.accession_no,
        "form": filing.form,
        "filing_date": filing.filing_date,
        "accepted_at": filing.acceptance_datetime,
        "period_end": filing.period_of_report,
        "text": filing.text(),
    }
    for filing in filings
]

pl.DataFrame(
    [
        {
            "accession_no": d["accession_no"],
            "filing_date": d["filing_date"],
            "period_end": d["period_end"],
            "characters": len(d["text"]),
        }
        for d in documents
    ]
)

# %% [markdown]
# 值得将受理时间戳与申报日期一并保留。收盘后受理的申报会在当晚公开，并可于次日上午用于交易；若策略只根据申报日期行动，
# 每次盘后提交都会让它提前数小时交易。

# %% [markdown]
# <a id="3-cleaning"></a>
#
# ## 3. 清理
#
# `filing.text()` 返回的已经是文本而非标记语言，但直接获取文档的流程会得到 HTML，因此转换步骤应放在这里。唯一必须保留的是
# 段落边界：若转换器用空格连接所有内容，就会破坏第 6 部分变化检测所比较的基本单位。


# %%
def html_to_text(html: str, drop_tables: bool = False) -> str:
    """将申报文件的 HTML 转为文本，并为每个块级元素保留一个换行符。"""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for element in soup(["script", "style"]):
        element.decompose()
    if drop_tables:
        # 叙述章节中的财务表格包含数字而非文本；
        # 情绪分析中删除它们是合理的，但需要读取表格数字的分析不能这么做。
        for table in soup.find_all("table"):
            table.decompose()
    return soup.get_text(separator="\n")


def clean_text(text: str) -> str:
    """移除申报文件中的版式杂项并规范空白字符，同时保留段落结构。"""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 页面版式杂项仅按整行匹配，以免误删句子中的相关提及。
    text = re.sub(r"(?im)^\s*table of contents\s*$", "", text)
    text = re.sub(r"(?im)^\s*page\s+\d+\s*$", "", text)
    text = re.sub(r"(?im)^\s*\d+\s*of\s*\d+\s*$", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[_=\-]{3,}", " ", text)
    text = re.sub(r"[•●◦▪]", " ", text)
    text = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# %% [markdown]
# <a id="4-finding-a-section"></a>
#
# ## 4. 定位章节
#
# 直观做法是搜索项目标题，并截取到下一个项目标题之前。但对每份申报而言，这种做法从第一步就会失败：项目标题先出现在目录中，
# 然后才作为正文标题出现；叙述部分还会在交叉引用其他项目时再次提到它。
#
# 统计一份真实文档中的匹配次数，是最快了解问题规模的方法。

# %%
first = documents[0]
for section, config in SECTIONS[FORM].items():
    matches = [
        m.start()
        for pattern in config["starts"]
        for m in re.finditer(pattern, first["text"], FLAGS)
    ]
    print(f"{section}: {len(matches)} places match the heading pattern")

# %% [markdown]
# 每个章节标题都会在多处匹配到，但只有一处是真正的章节。区分依据是**跨度**：目录条目一两行后就会接着下一个目录条目；而
# 真正的章节标题之后，则是整段章节内容，直到下一个项目开始。选择延伸到自身结束模式跨度最长的候选，就能找到正文章节，而
# 不必知道目录在哪里结束，也能适应不同申报者的目录排版。


# %%
def extract_section(text: str, section: str, form: str) -> str | None:
    """返回该章节标题与下一个项目标题之间跨度最长的片段。"""
    config = SECTIONS[form][section]

    # 10-Q 的风险因素位于 Part II，而 Part I 也有一个含义不同的 Item 1A。
    # 若章节定义了起始标记，则从该标记之后开始搜索。
    offset, haystack = 0, text
    if marker := config.get("after"):
        if found := re.search(marker, text, FLAGS):
            offset, haystack = found.start(), text[found.start() :]

    starts = sorted(
        {
            offset + m.end()
            for pattern in config["starts"]
            for m in re.finditer(pattern, haystack, FLAGS)
        }
    )
    if not starts:
        return None

    best = None
    for start in starts:
        end = len(text)
        for pattern in config["ends"]:
            if found := re.search(pattern, text[start:], FLAGS):
                end = start + found.start()
                break
        if best is None or (end - start) > (best[1] - best[0]):
            best = (start, end)
    return clean_text(text[best[0] : best[1]])


# %% [markdown]
# <a id="5-the-dataset-and-whether-the-extraction-worked"></a>
#
# ## 5. 数据集及抽取是否成功
#
# 每份申报、每个章节各占一行，并以 accession number 为键。质量检查依据词数判断抽取结果：抽取可能失败，表现为空、只返回一个
# 片段（跨度规则出错时可能是目录条目），或越过章节结尾，把下一个项目也一并吞进去。

# %%
records = [
    {
        "cik": document["cik"],
        "company_name": document["company_name"],
        "accession_no": document["accession_no"],
        "form": document["form"],
        "filing_date": document["filing_date"],
        "accepted_at": document["accepted_at"],
        "period_end": document["period_end"],
        "section": section,
        "text": extracted or "",
        "word_count": len(extracted.split()) if extracted else 0,
    }
    for document in documents
    for section in SECTIONS[FORM]
    for extracted in [extract_section(document["text"], section, FORM)]
]
dataset = pl.DataFrame(records).with_columns(
    quality=pl.when(pl.col("word_count") == 0)
    .then(pl.lit("nothing extracted"))
    .when(pl.col("word_count") < MIN_SECTION_WORDS)
    .then(pl.lit("too short"))
    .when(pl.col("word_count") > MAX_SECTION_WORDS)
    .then(pl.lit("ran past the boundary"))
    .otherwise(pl.lit("ok")),
    # 若抽取的章节吞入了下一个项目，其文本中就会包含下一个项目的标题。
    boundary_leak=pl.when(pl.col("section") == "mda")
    .then(pl.col("text").str.contains(r"(?im)^\s*ITEM\s*8\b"))
    .when(pl.col("section") == "risk_factors")
    .then(pl.col("text").str.contains(r"(?im)^\s*ITEM\s*1B\b"))
    .otherwise(False),
)

print(f"Extractions attempted: {len(dataset)}")
print(f"Extractions the quality check passed: {(dataset['quality'] == 'ok').sum()}")
print(f"Extractions carrying the next item's heading: {int(dataset['boundary_leak'].sum())}")
dataset.select("accession_no", "filing_date", "section", "word_count", "quality", "boundary_leak")

# %% [markdown]
# 重点是报告整体成功率，而不是凭肉眼检查一份抽取结果。只有两份申报时，这只是形式流程；面对数千份文档时，这是发现某个
# 申报者的排版变化是否悄悄导致整列为空的唯一办法，而且同样三个字段可以原样扩展到大规模语料。

# %%
latest_sections = dataset.filter(pl.col("accession_no") == documents[0]["accession_no"]).sort(
    "word_count", descending=True
)
labels = {"business": "Business", "risk_factors": "Risk Factors", "mda": "MD&A"}
fig = px.bar(
    latest_sections.with_columns(label=pl.col("section").replace(labels)).to_pandas(),
    x="word_count",
    y="label",
    orientation="h",
    title="Risk factors are several times longer than any other narrative section",
    labels={"word_count": "Words extracted", "label": ""},
    color_discrete_sequence=[COLORS["blue"]],
    text="word_count",
)
fig.update_traces(textposition="outside", cliponaxis=False)
fig.update_layout(
    height=320,
    yaxis=dict(autorange="reversed"),
    xaxis_range=[0, float(latest_sections["word_count"].max()) * 1.18],
    margin=dict(l=120, r=60),
)
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of the words extracted from each narrative section of the most recent "
    "filing. The risk factors bar is several times longer than the other two, which are of "
    "similar length to each other.",
)

# %% [markdown]
# 这些比例说明了风险因素为何是语料中被挖掘最多的章节。但这也是该章节难以使用的原因：如此长的文本每年都会因与业务无关的
# 原因发生一些变化，因此信号在于变化了什么，而非文本写了什么。

# %% [markdown]
# <a id="6-what-changed-between-the-two-filings"></a>
#
# ## 6. 两份申报之间发生了什么变化
#
# 可以直接比较连续两份申报中的同一章节。两项测量各有用途，回答的问题也不同。对词汇计算的 **Jaccard 相似度**衡量两份文本
# 共享多少内容，也就是衡量文本漂移。**新申报中有、旧申报中没有的段落**属于新增内容，可能揭示了管理层决定开始披露的风险。


# %%
def vocabulary_overlap(old: str, new: str) -> dict:
    """计算两份文档的共同词汇，以及各自独有的词汇。"""
    old_words, new_words = set(old.lower().split()), set(new.lower().split())
    union = old_words | new_words
    return {
        "jaccard_similarity": len(old_words & new_words) / len(union) if union else 0.0,
        "words_only_in_new": len(new_words - old_words),
        "words_only_in_old": len(old_words - new_words),
    }


def added_paragraphs(old: str, new: str, min_characters: int = 200) -> list[str]:
    """返回新文档中未在旧文档中逐字出现的段落。"""
    old_paragraphs = {p.strip().lower() for p in old.split("\n\n")}
    return [
        paragraph.strip()
        for paragraph in new.split("\n\n")
        if len(paragraph.strip()) >= min_characters
        and paragraph.strip().lower() not in old_paragraphs
    ]


# %%
CHANGE_SECTION = "risk_factors"
newer, older = documents[0]["accession_no"], documents[1]["accession_no"]
comparable = dataset.filter(
    (pl.col("section") == CHANGE_SECTION)
    & (pl.col("quality") == "ok")
    & ~pl.col("boundary_leak")
    & pl.col("accession_no").is_in([older, newer])
)

# 通过质量检查后再进行申报比较。若旧版章节为空，
# 相似度会计为零，新版的每段都被标记为新增，
# 看起来像公司重写了风险因素，而不是抽取失败。
if comparable.height < 2:
    additions = []
    print(f"Both filings' {CHANGE_SECTION} did not pass the quality check; no comparison made.")
else:
    texts = {row["accession_no"]: row["text"] for row in comparable.iter_rows(named=True)}
    overlap = vocabulary_overlap(texts[older], texts[newer])
    additions = added_paragraphs(texts[older], texts[newer])
    print(f"Comparing {CHANGE_SECTION} between {older} and {newer}")
    for name, value in overlap.items():
        print(f"  {name}: {value:.3f}" if isinstance(value, float) else f"  {name}: {value}")
    print(f"  paragraphs in the newer filing that are not verbatim in the older: {len(additions)}")

# %% [markdown]
# 词汇高度重合但仍有大量段落变化，是常见结果。这也说明仅靠词汇指标不适合检测变化：申报者可以彻底改写一个段落，却不引入
# 任何新词。
#
# 段落比较采用精确匹配而非模糊比较，因此只要一个分句改写，整个段落就会被计为新增。对变化检测信号而言，这会多报，但不会漏报；
# 对供人工审阅的筛查来说，这种方向更安全。生产版本则会计算段落之间的相似度，而不是只判断它们是否完全相同。

# %%
for i, paragraph in enumerate(additions[:3], 1):
    print(f"--- changed paragraph {i} ---")
    print(paragraph[:400] + ("..." if len(paragraph) > 400 else ""))
    print()

# %% [markdown]
# <a id="7-saving-the-dataset"></a>
#
# ## 7. 保存数据集
#
# 保存为 Parquet，以 accession number 为键，并同时保存时间戳和章节名称。原始申报文本不会一并保存：它可以根据 accession
# number 重新获取，而且文件大小是这些元数据的 20 倍。

# %%
output_file = OUTPUT_DIR / "sec_filing_sections.parquet"
dataset.write_parquet(output_file)
print(f"Wrote {len(dataset)} rows to {output_file}")
pl.read_parquet(output_file).select("accession_no", "section", "word_count", "quality")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. 项目编号因表格类型而异。10-K 的管理层讨论与分析位于 Item 7，10-Q 的 Part I 则位于 Item 2，因此为其中一种表格类型构建的
#    抽取器用于另一种类型时会悄然返回空结果。应根据表格类型选择模式，而不是默认使用一种模式。
# 2. 一个项目标题会在申报文件中多次出现——目录中、交叉引用中，以及一次真正的章节标题。第一次匹配几乎从来都不是目标；
#    匹配项到下一个项目之间的跨度才是区分依据：目录条目只有一两行，正文章节则有数千行。
# 3. 清理文本时要保留段落边界，因为变化检测按段落比较；若转换器用空格连接文本块，就会不可逆地破坏这些边界。
# 4. 应报告整体抽取率，而不是只展示一个例子。抽取失败是隐蔽的——章节位置只返回一段看似合理的短文本；在大规模语料中，
#    只有统计空结果、过短结果和延伸到下一个项目标题的结果，才能发现这种问题。
# 5. 用 accession number 作为数据集主键，并保留受理时间戳。存在更正申报时，公司和日期不足以唯一标识一份申报；收盘后受理的
#    文件也要等到下一个交易时段才能用于交易。
# 6. 词汇重合度与段落变化衡量的是不同内容。申报者可以改写段落而不增加新词，因此仅依靠词汇构建的信号会漏掉真正重要的改写。
