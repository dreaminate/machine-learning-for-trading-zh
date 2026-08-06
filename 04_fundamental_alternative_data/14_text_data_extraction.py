# ---
# jupyter:
#   jupytext:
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
# # 文本数据抽取（Text Data Extraction）：结构化非结构化金融文档
#
# **第 4 章：基本面与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：文本数据集工程见第 4.5 节
#
# ## 研究目的
#
# 公司申报文件中包含大量有价值的非结构化信息。本 notebook 演示如何从 10-K 与
# 10-Q 申报文件中提取并结构化 MD&A、Risk Factors 等高价值文本块，形成清洁的数据集，
# 供后续章节开展 NLP 分析。
#
# ## 学习目标
#
# 完成本 notebook 后，你应能够：
# - 理解 SEC EDGAR 申报文件的结构；
# - 从 10-K/10-Q 申报文件中提取 MD&A、Risk Factors 等指定章节；
# - 清洗并规范化抽取文本；
# - 构造符合时点要求（point-in-time）的文本数据集；
# - 为后续 NLP 分析准备数据。
#
# ## 前后关联
#
# - **上游**：通过 `02_sec_filing_explorer.py` 访问 SEC EDGAR 申报文件；
# - **下游**：第 10 章 `08_text_feature_evaluation.py`，NLP 特征工程；
# - **相关内容**：`02_sec_filing_explorer.py`，申报文件访问。
#
# ## 核心概念
#
# - **10-K**：包含完整公司信息的年度报告；
# - **10-Q**：包含中期财务信息的季度报告；
# - **MD&A**：管理层对财务状况与经营成果的讨论和分析；
# - **Risk Factors**：对重大风险的强制披露；
# - **Item Number**：SEC 申报文件中的标准章节编号，例如 Item 7 为 MD&A。

# %%
"""从 SEC 申报文件中提取并结构化高价值文本块，供 NLP 分析使用。"""

import warnings

warnings.filterwarnings("ignore")

import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from bs4 import BeautifulSoup
from edgar import Company, set_identity

# %% tags=["parameters"]
# 默认配置；CI 中由 Papermill 注入覆盖参数
EDGAR_TICKER = "AAPL"
EDGAR_FORM = "10-K"

# %% [markdown]
# ## 1. SEC 申报文件结构
#
# 10-K 申报文件遵循标准结构：
#
# | Item | 章节 | 内容 |
# |------|---------|------|
# | Item 1 | Business | 公司说明与经营情况 |
# | Item 1A | Risk Factors | 业务面临的重大风险 |
# | Item 7 | MD&A | 管理层对财务状况的分析 |
# | Item 7A | Quantitative Disclosures | 市场风险敞口 |
# | Item 8 | Financial Statements | 经审计财务报表 |
#
# 对 NLP 分析最有价值的章节：
# - **Item 1A（Risk Factors）**：情绪、风险主题及其时间变化；
# - **Item 7（MD&A）**：管理层对经营表现的判断。

# %%
# 定义章节抽取规则
# 注意：相同内容在 10-K 与 10-Q 中使用不同的 Item 编号
# 10-K：MD&A = Item 7，Risk Factors = Item 1A
# 10-Q：MD&A = Item 2（Part I），Risk Factors = Item 1A（Part II，如有更新）

SECTION_PATTERNS_10K = {
    "risk_factors": {
        # 使用行首锚定规则，避免误匹配目录（Table of Contents）
        "start_patterns": [
            r"^\s*ITEM\s*1A\.?\s*[-–—]?\s*RISK\s*FACTORS",
            r"^\s*Item\s*1A\.?\s*[-–—]?\s*Risk\s*Factors",
        ],
        "end_patterns": [
            r"^\s*ITEM\s*1B\b",
            r"^\s*ITEM\s*2\b",
            r"^\s*Item\s*1B\b",
            r"^\s*Item\s*2\b",
        ],
        "item_number": "1A",
    },
    "mda": {
        # 同时处理直撇号（U+0027）与弯撇号（U+2019）
        "start_patterns": [
            r"^\s*ITEM\s*7\.?\s*[-–—]?\s*MANAGEMENT(?:'|\u2019)?S?\s*DISCUSSION",
            r"^\s*Item\s*7\.?\s*[-–—]?\s*Management(?:'|\u2019)?s?\s*Discussion",
        ],
        "end_patterns": [
            r"^\s*ITEM\s*7A\b",
            r"^\s*ITEM\s*8\b",
            r"^\s*Item\s*7A\b",
            r"^\s*Item\s*8\b",
        ],
        "item_number": "7",
    },
    "business": {
        "start_patterns": [
            r"^\s*ITEM\s*1\.?\s*[-–—]?\s*BUSINESS",
            r"^\s*Item\s*1\.?\s*[-–—]?\s*Business",
        ],
        "end_patterns": [
            r"^\s*ITEM\s*1A\b",
            r"^\s*ITEM\s*2\b",
            r"^\s*Item\s*1A\b",
            r"^\s*Item\s*2\b",
        ],
        "item_number": "1",
    },
}

# 10-Q 与 10-K 使用不同的抽取规则
SECTION_PATTERNS_10Q = {
    "risk_factors": {
        # 10-Q 的风险因素更新位于 Part II, Item 1A
        # 使用支持 MULTILINE 的行首锚定规则，由 extract_section 处理
        "start_patterns": [
            r"^\s*ITEM\s*1A\.?\s*[-–—]?\s*RISK\s*FACTORS",
            r"^\s*Item\s*1A\.?\s*[-–—]?\s*Risk\s*Factors",
        ],
        "end_patterns": [
            r"^\s*ITEM\s*1B\b",
            r"^\s*ITEM\s*2\b",
            r"^\s*Item\s*2\b",
        ],
        "item_number": "1A",
        # 对 10-Q 风险因素，优先匹配 PART II 之后的内容
        "require_after": r"PART\s*II",
    },
    "mda": {
        # 10-Q 的 MD&A 位于 Part I, Item 2，而不是 Item 7
        # 同时处理直撇号与弯撇号
        "start_patterns": [
            r"^\s*ITEM\s*2\.?\s*[-–—]?\s*MANAGEMENT(?:'|\u2019)?S?\s*DISCUSSION",
            r"^\s*Item\s*2\.?\s*[-–—]?\s*Management(?:'|\u2019)?s?\s*Discussion",
        ],
        "end_patterns": [
            r"^\s*ITEM\s*3\b",
            r"^\s*Item\s*3\b",
        ],
        "item_number": "2",
    },
}

# 默认使用 10-K 规则，以保持向后兼容
SECTION_PATTERNS = SECTION_PATTERNS_10K


def get_patterns_for_form(form_type: str) -> dict:
    """根据申报类型取得相应的章节抽取规则。"""
    form_type_upper = form_type.upper() if form_type else "10-K"
    if "10-Q" in form_type_upper:
        return SECTION_PATTERNS_10Q
    return SECTION_PATTERNS_10K


# %% [markdown]
# ## 2. 文本清洗函数
#
# SEC 原始申报文件包含 HTML、特殊字符和格式信息，需要先行清洗。


# %%
def clean_html(html_text: str, drop_tables: bool = False) -> str:
    """移除 HTML 标签并转为纯文本，同时保留段落边界。"""
    if not html_text:
        return ""

    soup = BeautifulSoup(html_text, "html.parser")

    # 移除 script 与 style 元素
    for script in soup(["script", "style"]):
        script.decompose()

    # 可选移除表格，例如叙述章节中内嵌的财务表格
    if drop_tables:
        for table in soup.find_all("table"):
            table.decompose()

    # 使用换行符作为分隔符，保留段落边界
    text = soup.get_text(separator="\n")

    return text


# %%
def clean_text(text: str) -> str:
    """清洗抽取文本，同时保留段落分隔。

    移除常见申报文件杂项并规范空白字符，但不把全部内容压成一行，从而保留段落结构，
    供后续文本分块与变更检测使用。
    """
    if not text:
        return ""

    # 统一换行符
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 移除常见申报文件杂项；为避免误删，使用行首锚定
    text = re.sub(r"(?im)^\s*table of contents\s*$", "", text)
    text = re.sub(r"(?im)^\s*page\s+\d+\s*$", "", text)
    text = re.sub(r"(?im)^\s*\d+\s*of\s*\d+\s*$", "", text)

    # 移除 URL
    text = re.sub(r"https?://\S+", "", text)

    # 移除重复的特殊字符，但保留换行符
    text = re.sub(r"[_=\-]{3,}", " ", text)
    text = re.sub(r"[•●◦▪]", " ", text)

    # 规范每行内部的空格，同时保留换行
    text = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n"))

    # 将连续空行压缩为段落分隔
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    return text


# %%
def normalize_for_analysis(text: str) -> str:
    """为 NLP 分析规范化文本。

    转为小写，可按需移除数字，并统一格式。
    """
    if not text:
        return ""

    # 转为小写
    text = text.lower()

    # 统一常见缩写
    text = re.sub(r"\bu\.s\.?\b", "united states", text)
    text = re.sub(r"\be\.g\.?\b", "for example", text)
    text = re.sub(r"\bi\.e\.?\b", "that is", text)

    # 移除表示所有格的 's
    text = re.sub(r"'s\b", "", text)

    # 是否移除数字取决于具体用途
    # text = re.sub(r"\d+", "", text)

    return text


# 测试清洗过程
sample_html = """
<p>ITEM 1A. RISK FACTORS</p>
<p>The following risks could <b>materially</b> affect our business:</p>
<p>• Competition may increase</p>
<p>• Economic conditions may deteriorate</p>
<p>Page 15 of 120</p>
<p>Table of Contents</p>
"""

cleaned = clean_text(clean_html(sample_html))
print("Sample cleaning:")
print(f"Original HTML length: {len(sample_html)}")
print(f"Cleaned text: {cleaned}")

# %% [markdown]
# ## 3. 章节抽取


# %%
def extract_section(text: str, section_name: str, patterns: dict = None) -> str | None:
    """使用锚定的 Item 边界，从 10-K/10-Q 申报文件中提取指定章节。

    为处理目录中的重复标题，先查找全部 `start_pattern` 匹配项，再选择从起点到下一
    `end_pattern` 之间内容最长的候选区间。同一长度检验也会过滤正文中的行内引用，
    因为这类引用后面不会紧接与 Item N+1 匹配的结束规则。

    参数
    ----
    text : str
        完整申报文件文本。
    section_name : str
        待提取章节的名称，例如 `risk_factors`、`mda`。
    patterns : dict
        自定义抽取规则；未提供时使用 `SECTION_PATTERNS`。

    返回
    ----
    str or None
        抽取出的章节文本；若没有候选区间包含足够内容，则返回 `None`。
    """
    if not text:
        return None

    if patterns is None:
        patterns = SECTION_PATTERNS

    if section_name not in patterns:
        raise ValueError(f"Unknown section: {section_name}")

    config = patterns[section_name]
    flags = re.IGNORECASE | re.MULTILINE | re.DOTALL

    # 某些规则要求从指定标记后开始匹配，例如 10-Q 风险因素的 PART II
    offset = 0
    search_text = text
    require_after = config.get("require_after")
    if require_after:
        after_match = re.search(require_after, search_text, flags)
        if after_match:
            offset = after_match.start()
            search_text = search_text[after_match.start() :]

    # 汇总所有起始规则对应的候选起点
    starts: list[int] = []
    for pattern in config["start_patterns"]:
        starts.extend(offset + m.end() for m in re.finditer(pattern, search_text, flags))
    if not starts:
        return None
    starts = sorted(set(starts))

    # 对每个候选起点，查找下一项结束规则并计算区间长度。真实章节会比目录条目长，
    # 因为目录条目之后通常只隔几十个字符就会出现下一条目录记录。
    best_span: tuple[int, int] | None = None
    for start_pos in starts:
        end_pos = len(text)
        for end_pattern in config["end_patterns"]:
            end_match = re.search(end_pattern, text[start_pos:], flags)
            if end_match:
                end_pos = start_pos + end_match.start()
                break
        span = end_pos - start_pos
        if best_span is None or span > (best_span[1] - best_span[0]):
            best_span = (start_pos, end_pos)

    if best_span is None or (best_span[1] - best_span[0]) < 200:
        return None

    return clean_text(text[best_span[0] : best_span[1]])


# 构造用于演示的 10-K 样本文本
sample_10k = """
FORM 10-K
ANNUAL REPORT

Table of Contents

PART I

ITEM 1. BUSINESS

Our company is a leading provider of technology solutions for enterprise
customers worldwide. We design, manufacture, and support a portfolio of
hardware, software, and cloud services that help organizations modernize
their data infrastructure.

We operate across three reportable segments — Cloud Platform, Enterprise
Software, and Professional Services — and sell directly through a global
sales force as well as a network of channel partners. Our customers span
financial services, healthcare, public sector, and manufacturing.

Recent strategic initiatives include expanding our hyperscale data center
footprint, deepening integrations with leading public cloud providers,
and broadening our generative-AI product portfolio.

ITEM 1A. RISK FACTORS

An investment in our securities involves a high degree of risk.
You should carefully consider the following risk factors:

COMPETITION RISKS
We face significant competition from larger companies with more resources.
New entrants may disrupt our market position.

ECONOMIC RISKS
Economic downturns could reduce customer spending on our products.
Currency fluctuations may impact our international revenue.

REGULATORY RISKS
Changes in regulations could increase our compliance costs.
Data privacy laws continue to evolve across jurisdictions.

ITEM 1B. UNRESOLVED STAFF COMMENTS

None.

ITEM 2. PROPERTIES

We lease our headquarters in San Francisco, California.

PART II

ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION

Overview
The past year has been transformative for our company.
Revenue increased 25% driven by strong product adoption.

Results of Operations
Our gross margin improved to 72% from 68% in the prior year.
Operating expenses remained well controlled.

Liquidity and Capital Resources
We ended the year with $500 million in cash.
We believe current resources are sufficient for operations.

ITEM 7A. QUANTITATIVE AND QUALITATIVE DISCLOSURES ABOUT MARKET RISK

We are exposed to interest rate and foreign currency risks.

ITEM 8. FINANCIAL STATEMENTS
"""

for section in ["business", "risk_factors", "mda"]:
    extracted = extract_section(sample_10k, section)
    if extracted:
        preview = extracted[:200] + "..." if len(extracted) > 200 else extracted
        print(f"{section.upper()} ({len(extracted)} chars):")
        print(preview)
        print()

# %% [markdown]
# ## 4. 构造文本数据集


# %%
_DEFAULT_SECTIONS = ("risk_factors", "mda")


def create_text_dataset(
    filings: list[dict], sections: list[str] = _DEFAULT_SECTIONS
) -> pl.DataFrame:
    """根据多份申报文件构造结构化数据集。

    参数
    ----
    filings : list of dict
        每个 dict 应包含：
        - `cik`：公司 CIK；
        - `company_name`：公司名称；
        - `accession_no`：EDGAR accession number，即稳定的申报文件标识；
        - `filing_date`：申报日期；
        - `accepted_at`：SEC 接收时间戳，用于日内 PIT；
        - `period_end`：报告期末日期；
        - `filing_type`：10-K、10-Q 等；
        - `text`：原始申报文本。
    sections : list of str
        待提取的章节。

    返回
    ----
    pl.DataFrame
        采用 PIT 正确模式的结构化文本数据集。

    注意
    ----
    根据 `filing_type` 自动选择正确的章节抽取规则，即区分 10-K 与 10-Q。在 10-Q 中，
    MD&A 为 Item 2，而不是 10-K 中的 Item 7。
    """
    records = []

    for filing in filings:
        filing_type = filing.get("filing_type", "10-K")
        base_record = {
            "cik": filing.get("cik"),
            "company_name": filing.get("company_name"),
            # 稳定的申报文件标识；优先于 cik + filing_date
            "accession_no": filing.get("accession_no"),
            "filing_type": filing_type,
            # PIT 时间戳
            "filing_date": filing.get("filing_date"),
            "accepted_at": filing.get("accepted_at"),  # 日内 PIT
            "period_end": filing.get("period_end"),
        }

        text = filing.get("text", "")

        # 使用与申报类型匹配的抽取规则
        patterns = get_patterns_for_form(filing_type)

        for section in sections:
            # 跳过该申报类型未定义的章节
            if section not in patterns:
                continue

            extracted = extract_section(text, section, patterns)

            record = {
                **base_record,
                "section": section,
                "text": extracted or "",
                "text_length": len(extracted) if extracted else 0,
                "word_count": len(extracted.split()) if extracted else 0,
            }
            records.append(record)

    return pl.DataFrame(records)


# 使用符合 PIT 要求的模式构造申报文件样本
sample_filings = [
    {
        "cik": "0000320193",
        "company_name": "Apple Inc.",
        "accession_no": "0000320193-24-000081",
        "filing_date": datetime(2024, 10, 31),
        "accepted_at": datetime(2024, 10, 31, 16, 35, 12),  # SEC acceptance 时间戳
        "period_end": datetime(2024, 9, 28),
        "filing_type": "10-K",
        "text": sample_10k,
    },
    {
        "cik": "0000789019",
        "company_name": "Microsoft Corporation",
        "accession_no": "0000789019-24-000042",
        "filing_date": datetime(2024, 7, 30),
        "accepted_at": datetime(2024, 7, 30, 16, 5, 45),
        "period_end": datetime(2024, 6, 30),
        "filing_type": "10-K",
        "text": sample_10k,  # 演示中使用相同样本
    },
]

text_dataset = create_text_dataset(sample_filings)
text_dataset

# %% [markdown]
# ## 5. 文本统计与质量检查


# %%
def calculate_text_statistics(text: str) -> dict:
    """计算抽取文本的统计量。"""
    if not text:
        return {
            "word_count": 0,
            "sentence_count": 0,
            "avg_word_length": 0,
            "avg_sentence_length": 0,
            "unique_words": 0,
            "lexical_diversity": 0,
        }

    words = text.lower().split()
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    word_count = len(words)
    unique_words = len(set(words))

    return {
        "word_count": word_count,
        "sentence_count": len(sentences),
        "avg_word_length": np.mean([len(w) for w in words]) if words else 0,
        "avg_sentence_length": word_count / len(sentences) if sentences else 0,
        "unique_words": unique_words,
        "lexical_diversity": unique_words / word_count if word_count > 0 else 0,
    }


# %% [markdown]
# ### 检查抽取质量
# 标记潜在问题：章节缺失、抽取结果截断或边界污染。


# %%
def quality_check_extraction(df: pl.DataFrame, min_words: int = 100) -> pl.DataFrame:
    """检查抽取文本的质量。

    标记以下潜在问题：
    - Missing：抽取过程未返回内容；
    - Too short：抽取过程可能部分失败；
    - Too long：可能捕捉到额外章节；
    - Boundary leak：捕捉到下一章节的内容。
    """
    # 增加质量标记；顺序很重要，因为 0 < min_words，必须先检查缺失值
    result = df.with_columns(
        [
            pl.when(pl.col("word_count") == 0)
            .then(pl.lit("missing"))
            .when(pl.col("word_count") < min_words)
            .then(pl.lit("too_short"))
            .when(pl.col("word_count") > 50000)
            .then(pl.lit("suspiciously_long"))
            .otherwise(pl.lit("ok"))
            .alias("quality_flag")
        ]
    )

    # 检查边界污染，例如 MD&A 中出现 Item 8
    # 这表示结束边界未被正确识别
    result = result.with_columns(
        pl.when((pl.col("section") == "mda") & pl.col("text").str.contains(r"(?i)\bITEM\s*8\b"))
        .then(pl.lit(True))
        .when(
            (pl.col("section") == "risk_factors")
            & pl.col("text").str.contains(r"(?i)\bITEM\s*2\b.*\bPROPERTIES\b")
        )
        .then(pl.lit(True))
        .otherwise(pl.lit(False))
        .alias("possible_boundary_leak")
    )

    return result


text_dataset_checked = quality_check_extraction(text_dataset)
text_dataset_checked.select(["company_name", "section", "word_count", "quality_flag"])

# %%
sample_text = text_dataset.filter(
    (pl.col("section") == "risk_factors") & (pl.col("word_count") > 0)
)["text"][0]

stats = calculate_text_statistics(sample_text)
print("Text Statistics (Risk Factors section):")
for k, v in stats.items():
    print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")

# %% [markdown]
# ## 6. 跨期变更分析
#
# 跟踪不同申报文件之间 MD&A 与 Risk Factors 的变化。


# %%
def calculate_text_similarity(text1: str, text2: str) -> dict:
    """计算两份文本文档的相似度。

    使用简单的词语重叠指标，即 Jaccard 相似度。实际研究可考虑 TF-IDF 或 embedding。
    """
    if not text1 or not text2:
        return {"jaccard": 0, "word_overlap_pct": 0}

    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())

    intersection = words1 & words2
    union = words1 | words2

    jaccard = len(intersection) / len(union) if union else 0
    overlap_pct = len(intersection) / len(words1) if words1 else 0

    return {
        "jaccard_similarity": jaccard,
        "word_overlap_pct": overlap_pct,
        "new_words": len(words2 - words1),
        "removed_words": len(words1 - words2),
    }


# %%
def extract_new_risk_factors(old_text: str, new_text: str) -> list[str]:
    """通过查找新增段落，识别可能新增的风险因素。

    简单规则：新申报文件中存在、旧申报文件中不存在的段落。
    """
    if not old_text or not new_text:
        return []

    # 拆分为段落
    old_paragraphs = set(p.strip().lower() for p in old_text.split("\n\n") if len(p.strip()) > 50)
    new_paragraphs = [p.strip() for p in new_text.split("\n\n") if len(p.strip()) > 50]

    new_risks = []
    for para in new_paragraphs:
        # 检查段落是否实质新增，即与全部旧段落的相似度都很低
        para_lower = para.lower()
        if para_lower not in old_paragraphs:
            # 简单检查；可用模糊匹配改进
            new_risks.append(para[:200] + "..." if len(para) > 200 else para)

    return new_risks[:5]  # 返回前 5 个新增条目


# %%
# 模拟两个版本的风险因素
old_risks = """
COMPETITION RISKS
We face significant competition from larger companies.

ECONOMIC RISKS
Economic downturns could reduce customer spending.
"""

new_risks = """
COMPETITION RISKS
We face significant competition from larger companies with more resources.

ECONOMIC RISKS
Economic downturns could reduce customer spending.

AI TECHNOLOGY RISKS
Rapid advances in artificial intelligence may disrupt our business model.
We may need to make significant investments to remain competitive.

CYBERSECURITY RISKS
We face increasing threats from sophisticated cyber attacks.
"""

similarity = calculate_text_similarity(old_risks, new_risks)
print("Similarity Metrics:")
for k, v in similarity.items():
    print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

new_items = extract_new_risk_factors(old_risks, new_risks)
print(f"\nNew Risk Factors Identified: {len(new_items)}")
for i, item in enumerate(new_items, 1):
    print(f"  {i}. {item[:100]}...")

# %% [markdown]
# ## 7. 保存数据集


# %%
def save_text_dataset(df: pl.DataFrame, output_path: str, format: str = "parquet") -> None:
    """将文本数据集保存到文件。

    参数
    ----
    df : pl.DataFrame
        文本数据集。
    output_path : str
        输出文件路径。
    format : str
        `'parquet'` 或 `'csv'`。
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if format == "parquet":
        df.write_parquet(path)
    elif format == "csv":
        df.write_csv(path)
    else:
        raise ValueError(f"Unknown format: {format}")

    print(f"Saved {len(df)} records to {path}")


# %%
# 保存示例；为避免演示过程创建文件，此处保持注释
# save_text_dataset(text_dataset, "/tmp/sec_text_data.parquet")
print("\nTo save dataset:")
print("  save_text_dataset(text_dataset, 'data/sec_text_data.parquet')")

# %% [markdown]
# ## 8. 对实时 EDGAR 申报文件执行端到端流程
#
# 前述章节使用内嵌的 10-K 样本开发抽取流程。同一组辅助函数无需修改即可处理真实申报文件：
# `edgartools` 从 EDGAR 获取最新的 AAPL 10-K，再由 `extract_section`、`clean_text` 和
# `calculate_text_statistics` 处理，最终得到与前文合成样本结构相同的分章节汇总。
#
# SEC 要求每次请求都提供真实的 User-Agent 身份信息，并会屏蔽占位地址。
# 运行本节前，请在环境中将 `EDGAR_IDENTITY` 设置为
# `"Your Name your.email@domain.com"`：
#
# ```bash
# export EDGAR_IDENTITY="Jane Doe jane@example.org"
# ```
#
# 获取操作只读，由 edgartools 执行限速，通常在 1 至 3 秒内完成。

# %%
edgar_identity = os.environ.get("EDGAR_IDENTITY")
if not edgar_identity:
    raise RuntimeError(
        "EDGAR_IDENTITY environment variable is not set. The SEC requires a "
        "real User-Agent (name + email) for every EDGAR request and blocks "
        "placeholder addresses. Set it before running this section, e.g. "
        '`export EDGAR_IDENTITY="Jane Doe jane@example.org"`.'
    )
set_identity(edgar_identity)

company = Company(EDGAR_TICKER)
latest_filing = company.get_filings(form=EDGAR_FORM).latest()
print(
    f"{EDGAR_TICKER} {EDGAR_FORM}: accession {latest_filing.accession_no}, filed {latest_filing.filing_date}"
)

# %% [markdown]
# 获取申报文本后，使用与申报类型匹配的规则运行章节抽取器。价值最高的两个章节
# Risk Factors 与 MD&A 将以普通字符串返回，可直接用于 `clean_text`、分词或后续 NLP
# 特征工程。

# %%
real_text = latest_filing.text()
form_patterns = get_patterns_for_form(EDGAR_FORM)

real_risk = extract_section(real_text, "risk_factors", form_patterns)
real_mda = extract_section(real_text, "mda", form_patterns)
real_business = extract_section(real_text, "business", form_patterns)

real_stats = pl.DataFrame(
    [
        {
            "section": name,
            "extracted": text is not None,
            "char_count": len(text) if text else 0,
            "word_count": calculate_text_statistics(text)["word_count"] if text else 0,
        }
        for name, text in [
            ("business", real_business),
            ("risk_factors", real_risk),
            ("mda", real_mda),
        ]
    ]
)
real_stats

# %% [markdown]
# 成功运行时，每行词数均非零。第 5 节用于生成合成文本统计量的同一流程，无需修改即可
# 处理当前 SEC 申报文件。随后可把清洗后的字符串直接输入第 10 章 NLP 特征流程。

# %% [markdown]
# ## 9. 核心结论
#
# ### 文本抽取最佳实践
#
# 1. **使用行首锚定的正则表达式确定章节边界**
#    - Item 编号已经标准化，例如 Item 1A、Item 7；
#    - 具体格式仍有差异，需要准备多条带 `^` 锚点的规则；
#    - 从目录标记之后开始搜索，避免误匹配 Table of Contents。
#
# 2. **充分清洗，同时保留段落结构**
#    - 移除 HTML 标签与申报文件杂项；
#    - 规范每行*内部*的空白字符，但保留段落分隔；
#    - 段落结构支持跨期变更检测。
#
# 3. **验证抽取质量**
#    - 检查文本长度，过短通常表示抽取失败；
#    - 检查边界泄漏，例如 MD&A 中出现 Item 8；
#    - 持续记录质量指标，迭代优化规则。
#
# 4. **使用稳定标识维护时点信息**
#    - 使用 **accession number** 作为主键，而不是 `cik + filing_date`；
#    - 使用 **accepted_at** 保证日内 PIT 正确性；
#    - 同时保留 `filing_date` 与 `period_end`，支持不同查询方式。
#
# 5. **高效存储并保留审计链路**
#    - 大型数据集使用 Parquet 格式；
#    - 保存 CIK、accession、时间戳、章节等元数据；
#    - 可同时存储原始文本与清洗文本，保证结果可复现。
#
# ### 最有价值的章节
#
# | 章节 | Alpha 研究用途 |
# |---------|------------|
# | **Risk Factors（1A）** | 情绪分析、风险主题、变更检测 |
# | **MD&A（Item 7）** | 管理层情绪、展望变化 |
# | **Business（Item 1）** | 竞争地位、战略变化 |
#
# ### 后续内容
#
# 该结构化文本数据集是后续章节 NLP 方法的输入：
# - 情绪评分：识别正面或负面措辞；
# - 主题建模：识别文本主题；
# - 命名实体识别：提取公司、产品等实体；
# - 文本 embedding：衡量语义相似度。
