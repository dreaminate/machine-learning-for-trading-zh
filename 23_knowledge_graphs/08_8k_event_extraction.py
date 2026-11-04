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
# <a id="corporate-event-extraction-from-sec-8-k-filings-at-scale"></a>
#
# # 大规模抽取 SEC 8-K 申报文件中的公司事件
#
# **第 23 章：金融 AI 知识图谱** | 第 23.6 节
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **需要 Neo4j 和 GPU**：本 Notebook 需要 Neo4j 图数据库，并需要 GPU 运行命名实体识别和嵌入模型：
# > ```bash
# > docker compose --profile kg up -d neo4j
# > docker compose run --rm ml4t-gpu python 23_knowledge_graphs/08_8k_event_extraction.py
# > ```
#
#
# 本 Notebook 演示如何从 SEC 8-K 申报文件中大规模抽取事件，并通过批量 LLM 推理和确定性模式
# 规范化构建公司事件知识图谱。
#
# **学习目标**：
# - 从 8-K 申报文件中抽取结构化事件四元组（主体、关系、客体、时间戳）。
# - 根据明确的模式验证并规范化抽取出的事件。
# - 使用高效的 UNWIND 批量操作将事件图加载到 Neo4j。
# - 针对公司事件数据编写时序 Cypher 查询。
#
# **书中对应内容**：第 23 章第 23.6 节（时序完整性与防泄漏评估）
#
# **前置条件**：了解 `02_supply_chain_kg_construction` Notebook；加载图需要 Neo4j，抽取事件
# 需要由 GPU 支持的 Qwen 模型。

# %%
"""大规模抽取 SEC 8-K 申报文件中的公司事件。"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import textwrap
import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import matplotlib.pyplot as plt
import polars as pl
import torch

from data import load_sec_filings
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
# 生产默认值；测试时由 Papermill 覆盖。
# 预备的 SP100 8-K 语料包含约 1,249 份申报文件 × 101 家 SP100 公司 × 2020–2025 年。
# 为便于运行，Notebook 示例按 50 份申报文件设计。
# 将 MAX_FILINGS 设为 0 可处理全部预备语料（运行时间约为 10 倍）。
MAX_FILINGS = 50

# LLM 模型：加载到 CUDA 的本地 HuggingFace transformers 检查点。
#   默认：Qwen/Qwen2.5-7B-Instruct（fp16 约 14 GB，可轻松适配 24 GB GPU）。
#   备选：Qwen/Qwen3-8B（fp16 约 16 GB；支持原生思维模式）。
# 仅在使用 Qwen3 系列模型时将 ENABLE_THINKING 设为 True。
# ENABLE_THINKING=True 时，将 MAX_NEW_TOKENS 增至约 2048（思维链会消耗 token）。
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
ENABLE_THINKING = False
MAX_NEW_TOKENS = 512

# LLM 推理批次大小
BATCH_SIZE = 4  # 提示词较长，因此批次小于供应链抽取的批次

# 贪心解码可以固定各次运行的输出。启用采样（do_sample=True）后，即使温度较低，验证通过率、
# 修正次数和事件总数也会在不同运行间波动，详见第 23 章的诊断方法。
DO_SAMPLE = False
SEED = 42

# %%
set_global_seeds(SEED)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% [markdown]
# <a id="infrastructure-detection"></a>
#
# ## 基础设施检测
#
# 检测所需基础设施是否可用：运行 Qwen2.5-7B 需要 GPU，存储图需要 Neo4j。

# %%
# 正式事件抽取必须使用 GPU。
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required for the Qwen event-extraction run.")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# %%
# Neo4j 连接设置（从环境变量读取，或使用默认值）
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

from neo4j import GraphDatabase

NEO4J_DRIVER = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
NEO4J_DRIVER.verify_connectivity()
print(f"Neo4j connected: {NEO4J_URI}")

# %%
# 只加载已固定版本的本地检查点。正式运行时不得从网络下载模型。
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as transformers_logging

transformers_logging.set_verbosity_error()
transformers_logging.disable_progress_bar()

print(f"Loading local checkpoint {MODEL_NAME}...")
LLM_TOKENIZER = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    revision=MODEL_REVISION,
    padding_side="left",
    local_files_only=True,
)
if LLM_TOKENIZER.pad_token is None:
    LLM_TOKENIZER.pad_token = LLM_TOKENIZER.eos_token
LLM_MODEL = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    revision=MODEL_REVISION,
    dtype=torch.float16,
    device_map="cuda",
    local_files_only=True,
)
if LLM_MODEL.config._name_or_path != MODEL_NAME:
    raise RuntimeError(
        f"Loaded model identity {LLM_MODEL.config._name_or_path!r} != {MODEL_NAME!r}"
    )
parameter_devices = {parameter.device.type for parameter in LLM_MODEL.parameters()}
if parameter_devices != {"cuda"}:
    raise RuntimeError(f"Qwen parameters are not exclusively on CUDA: {parameter_devices}")
if not DO_SAMPLE:
    LLM_MODEL.generation_config.temperature = None
    LLM_MODEL.generation_config.top_p = None
    LLM_MODEL.generation_config.top_k = None
print(f"LLM loaded on {next(LLM_MODEL.parameters()).device}; batch size: {BATCH_SIZE}")

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 事件模式和抽取参数。

# %%
# 根据 SEC 8-K 条款编号确定事件类型
EVENT_TYPES = {
    "1.01": "Material Agreement",
    "2.01": "Acquisition/Disposition",
    "5.02": "Executive Change",
    "7.01": "Regulation FD Disclosure",
    "8.01": "Other Events",
}

RELATIONSHIP_TYPES = ["ANNOUNCED", "APPOINTED", "ACQUIRED", "VALUED_AT"]
META_TYPES = [
    "EXECUTIVE_CHANGE",
    "ACQUISITION",
    "STRATEGIC_PARTNERSHIP",
    "DISCLOSURE",
]

# CheckRules 验证设置
MAX_ENTITY_WORDS = 5
VALID_RELATIONS = set(RELATIONSHIP_TYPES)

# %% [markdown]
# <a id="2-8-k-filing-data"></a>
#
# ## 2. 8-K 申报文件数据
#
# 加载不可变的预备 8-K 语料。若输入缺失，则停止运行。


# %% [markdown]
# <a id="which-items-a-filing-reports"></a>
#
# ### 申报文件报告了哪些条款
#
# 8-K 会列出其所报告的条款，提示词会将这些条款作为上下文传给模型。一份申报文件可能同时报告
# 多个条款；而已存储文本中完全没有条款名称的申报文件也确实存在：预备文本只是摘录，条款标题
# 可能位于摘录之外。
#
# 返回匹配项列表而不是第一个匹配项，并将未匹配情况标为“未识别”而不是回退到 Other Events，
# 可以避免提示词把无法分类的申报文件说成 Other Events 披露。下方计数显示了两种情况出现的
# 频率。两者都不少见：相当一部分预备文件的存储文本没有列出任何条款，数十份文件列出了两个
# 条款；旧代码会返回模式中最先出现的条款。


# %%
def detect_item_numbers(text: str) -> list[str]:
    """按模式顺序返回申报文本中列出的所有 8-K 条款编号。"""
    return [item_num for item_num in EVENT_TYPES if f"Item {item_num}" in text]


def describe_items(items: list[str]) -> str:
    """将识别出的条款格式化后放入抽取提示词。"""
    if not items:
        return "not identified in the stored text"
    return "; ".join(f"{item} ({EVENT_TYPES[item]})" for item in items)


# %% [markdown]
# <a id="immutable-input-identity"></a>
#
# ### 不可变的输入标识
#
# 对 Notebook 实际读取的语料进行哈希，而不是对加载器碰巧打开的文件进行哈希。预备 8-K Parquet
# 文件的位置由 `load_sec_filings` 管理，因此在此重新推导路径会使 Notebook 依赖其无法控制的
# 存储布局；对返回的数据框计算哈希，则会根据内容固定其身份。
#
# 哈希必须包含抽取提示词读取的每个字段。`company_name` 和 `symbol` 会与文本一同传给模型；
# 因此，如果语料中的申报方名称发生变化而这两个字段未纳入哈希，抽取结果会变化，但运行标识不变。


# %%
HASHED_FILING_FIELDS = ("accession_no", "cik", "company_name", "filing_date", "symbol", "text")


def frame_sha256(frame: pl.DataFrame) -> str:
    """对用于标识申报文件的字段计算内容哈希，不受行顺序影响。"""
    digest = hashlib.sha256()
    for row in frame.select(HASHED_FILING_FIELDS).sort("accession_no").iter_rows(named=True):
        for field_name in HASHED_FILING_FIELDS:
            digest.update(hashlib.sha256(str(row[field_name]).encode()).digest())
    return digest.hexdigest()


# %%
filings_df = load_sec_filings("8-K", universe="sp100").sort(
    ["filing_date", "symbol", "accession_no"]
)
SOURCE_SHA256 = frame_sha256(filings_df)
SOURCE_ROWS = filings_df.height

# %% [markdown]
# 如果哈希遗漏了提示词读取的字段，那比没有哈希更糟：它会声称抽取结果具有实际并不存在的身份。
# 逐一修改某一行中的每个哈希字段，并要求摘要随之变化，才能使这一主张可检查。

# %%
_probe = filings_df.head(1)
_probe_digest = frame_sha256(_probe)
for _field in HASHED_FILING_FIELDS:
    _mutated = _probe.with_columns((pl.col(_field).cast(pl.Utf8) + pl.lit("x")).alias(_field))
    if frame_sha256(_mutated) == _probe_digest:
        raise RuntimeError(f"frame_sha256 does not depend on {_field}")
print(f"Content hash depends on all {len(HASHED_FILING_FIELDS)} hashed filing fields")
required_columns = {"accession_no", "cik", "filing_date", "symbol", "text"}
missing_columns = required_columns - set(filings_df.columns)
if missing_columns:
    raise ValueError(f"Staged 8-K corpus is missing required fields: {sorted(missing_columns)}")
null_counts = filings_df.select(
    pl.col(column).is_null().sum().alias(column) for column in sorted(required_columns)
).row(0, named=True)
if any(null_counts.values()):
    raise ValueError(f"Staged 8-K corpus contains null required fields: {null_counts}")
accession_conflicts = (
    filings_df.group_by("accession_no")
    .agg(
        pl.col("cik").n_unique().alias("ciks"),
        pl.col("filing_date").n_unique().alias("filing_dates"),
        pl.col("text").n_unique().alias("texts"),
    )
    .filter((pl.col("ciks") > 1) | (pl.col("filing_dates") > 1) | (pl.col("texts") > 1))
)
if accession_conflicts.height:
    raise ValueError("Duplicate accessions disagree on filing identity or text.")
filings_df = filings_df.unique(subset="accession_no", keep="first", maintain_order=True)
UNIQUE_SOURCE_FILINGS = filings_df.height

# %%
filings_df = filings_df.with_columns(
    pl.col("text").map_elements(detect_item_numbers, return_dtype=pl.List(pl.Utf8)).alias("items")
)
_item_counts = filings_df.get_column("items").list.len().value_counts().sort("items")
print("Items named per filing (count of filings by number of items named):")
print(_item_counts)
_no_item = filings_df.filter(pl.col("items").list.len() == 0).height
_multi_item = filings_df.filter(pl.col("items").list.len() > 1).height
print(
    f"{_no_item} of {filings_df.height} filings name no item in their stored text, "
    f"and {_multi_item} name more than one"
)
if MAX_FILINGS > 0 and UNIQUE_SOURCE_FILINGS > MAX_FILINGS:
    stride = max(1, math.ceil(UNIQUE_SOURCE_FILINGS / MAX_FILINGS))
    filings_df = filings_df.gather_every(stride).head(MAX_FILINGS)
filing_data = filings_df.to_dicts()
if MAX_FILINGS > 0 and len(filing_data) != min(MAX_FILINGS, UNIQUE_SOURCE_FILINGS):
    raise RuntimeError("Deterministic filing selection did not produce the requested count.")
EXTRACTION_TIME = datetime.now(UTC).replace(microsecond=0).isoformat()
EXTRACTION_DATE = EXTRACTION_TIME[:10]
selected_accessions = [row["accession_no"] for row in filing_data]
SELECTED_ACCESSIONS_SHA256 = hashlib.sha256("\n".join(selected_accessions).encode()).hexdigest()
run_identity = {
    "source_sha256": SOURCE_SHA256,
    "selected_accessions_sha256": SELECTED_ACCESSIONS_SHA256,
    "model": MODEL_NAME,
    "model_revision": MODEL_REVISION,
    "do_sample": DO_SAMPLE,
    "max_new_tokens": MAX_NEW_TOKENS,
}
RUN_ID = hashlib.sha256(json.dumps(run_identity, sort_keys=True).encode()).hexdigest()[:24]
print(f"Staged source: {SOURCE_ROWS:,} filings; content SHA-256 {SOURCE_SHA256[:12]}...")
print(f"Unique SEC accessions: {UNIQUE_SOURCE_FILINGS:,}")
print(f"Deterministic extraction cohort: {len(filing_data)} filings")
print(f"Selected accessions SHA-256: {SELECTED_ACCESSIONS_SHA256}")
print(f"Run ID: {RUN_ID}")

# %% [markdown]
# <a id="3-event-extraction-schema"></a>
#
# ## 3. 事件抽取模式
#
# 定义事件四元组结构。


# %% [markdown]
# <a id="eventquadruple"></a>
#
# ### EventQuadruple（事件四元组）
#
# 每个抽取出的事件都遵循 FinDKG 四元组格式：（主体、关系、客体、时间戳），并可带有可选元数据。
# 这与第 23.6 节采用的时序知识图谱表示相对应。


# %%
@dataclass
class EventQuadruple:
    """遵循 FinDKG 四元组格式的事件抽取结果。"""

    event_id: str
    subject: str
    relation: str
    object: str
    timestamp: str
    public_date: str | None = None
    extraction_date: str | None = None
    meta_entity: str | None = None
    source_cik: str | None = None
    source_accession_no: str | None = None

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "timestamp": self.timestamp,
            "public_date": self.public_date,
            "extraction_date": self.extraction_date,
            "meta_entity": self.meta_entity,
            "source_cik": self.source_cik,
            "source_accession_no": self.source_accession_no,
        }


# %% [markdown]
# <a id="checkrulesresult"></a>
#
# ### CheckRulesResult（规则检查结果）
#
# 用于封装 CheckRules 验证结果，记录违反了哪些规则以及如何修正。


# %%
@dataclass
class CheckRulesResult:
    """CheckRules 验证结果。"""

    is_valid: bool
    violations: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)


# %%
@dataclass
class ExtractionResult:
    """一份申报文件的守恒抽取结果。"""

    accession_no: str
    status: str
    events: list[EventQuadruple] = field(default_factory=list)
    error: str | None = None


# %% [markdown]
# <a id="4-llm-event-extraction"></a>
#
# ## 4. LLM 事件抽取
#
# 使用结构化提示词和 Qwen2.5-7B-Instruct 抽取事件。

# %%
EVENT_PROMPT_HEADER = """You are an expert financial analyst extracting corporate events from SEC 8-K filings.

Extract structured events as JSON following this schema:
{
  "events": [
    {
      "subject": "COMPANY NAME IN UPPERCASE",
      "relation": "RELATION_TYPE",
      "object": "TARGET NAME IN UPPERCASE",
      "timestamp": "YYYY-MM-DD",
      "meta_entity": "EVENT_CATEGORY"
    }
  ]
}
"""


# %%
EVENT_PROMPT_RULES = """RULES (CheckRules - follow exactly):
1. Entity names MUST be uppercase (e.g., "APPLE INC" not "Apple Inc.")
2. Entity names MUST be <= 5 words
3. NO leading articles (THE, A, AN)
4. Valid relations ONLY: ANNOUNCED, APPOINTED, ACQUIRED, VALUED_AT
5. Valid meta_entity: EXECUTIVE_CHANGE, ACQUISITION, STRATEGIC_PARTNERSHIP, DISCLOSURE
6. Dates in YYYY-MM-DD format

EVENT EXTRACTION EXAMPLES:

For executive appointments (Item 5.02):
- Subject: Company name
- Relation: APPOINTED
- Object: Person name
- meta_entity: EXECUTIVE_CHANGE

For acquisitions (Item 2.01):
- Subject: Acquiring company
- Relation: ACQUIRED
- Object: Target company
- meta_entity: ACQUISITION
- If price mentioned, add second event with VALUED_AT

For strategic announcements (Item 8.01):
- Subject: Company name
- Relation: ANNOUNCED
- Object: Brief description (<= 5 words)
- meta_entity: STRATEGIC_PARTNERSHIP or DISCLOSURE

Extract ALL events from the text. Be precise with dates - use the specific date mentioned, not the filing date.
"""
EVENT_EXTRACTION_PROMPT = f"{EVENT_PROMPT_HEADER}\n{EVENT_PROMPT_RULES}"

# %% [markdown]
# <a id="single-filing-extraction"></a>
#
# ### 单份申报文件抽取
#
# 使用 Qwen2.5-7B-Instruct 从一份 8-K 申报文件中抽取事件。


# %%
def build_event_prompt(filing: dict, max_chars: int | None = None) -> str:
    """为事件抽取构造用户提示词。"""
    filing_text = filing["text"].strip()
    if max_chars is not None:
        filing_text = filing_text[:max_chars]
    messages = [
        {"role": "system", "content": EVENT_EXTRACTION_PROMPT},
        {
            "role": "user",
            "content": f"""Company: {filing["company_name"]} ({filing["symbol"]})
Filing Date: {filing["filing_date"]}
Item: {describe_items(filing.get("items") or [])}

Text:
{filing_text}

Extract all events as JSON:""",
        },
    ]
    template_options = {}
    if "Qwen3" in MODEL_NAME:
        template_options["enable_thinking"] = ENABLE_THINKING
    return LLM_TOKENIZER.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **template_options,
    )


# %% [markdown]
# <a id="response-parser"></a>
#
# ### 响应解析器
#
# 将模型输出规范化为 `EventQuadruple` 对象；若模型响应不是有效的结构化 JSON，则抛出异常。


# %%
def extract_json_events(response: str) -> list[dict]:
    """从模型响应中提取事件列表。"""
    clean = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    fenced = re.search(r"```json\s*(.*?)\s*```", clean, re.DOTALL)
    unfenced = re.search(r"\{.*\}", clean, re.DOTALL)
    if fenced is None and unfenced is None:
        raise ValueError("response contains no JSON object")
    document = fenced.group(1) if fenced else unfenced.group(0)
    data = json.loads(document)
    raw_events = data.get("events")
    if not isinstance(raw_events, list):
        raise ValueError("JSON field 'events' must be a list")
    return raw_events


# %%
def parse_event_response(response: str, filing: dict) -> list[EventQuadruple]:
    """解析 LLM 响应，并保留申报文件与输出之间的对应关系。"""
    key = filing["accession_no"]
    try:
        parsed = []
        for position, event in enumerate(extract_json_events(response)):
            if not isinstance(event, dict):
                raise ValueError(f"event {position} is not an object")
            required = ("subject", "relation", "object", "timestamp", "meta_entity")
            if any(not isinstance(event.get(name), str) for name in required):
                raise ValueError(f"event {position} has missing or non-string fields")
            identity = "|".join(
                [
                    key,
                    str(position),
                    event["subject"],
                    event["relation"],
                    event["object"],
                    event["timestamp"],
                ]
            )
            parsed.append(
                EventQuadruple(
                    event_id=hashlib.sha256(identity.encode()).hexdigest()[:24],
                    subject=event["subject"].strip(),
                    relation=event["relation"].strip(),
                    object=event["object"].strip(),
                    timestamp=event["timestamp"].strip(),
                    public_date=str(filing["filing_date"]),
                    extraction_date=EXTRACTION_DATE,
                    meta_entity=event["meta_entity"].strip(),
                    source_cik=filing["cik"],
                    source_accession_no=key,
                )
            )
        return parsed
    except (json.JSONDecodeError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Could not parse extracted events for {key}: {exc}") from exc


# %% [markdown]
# <a id="single-filing-extraction-1"></a>
#
# ### 单份申报文件抽取
#
# 使用本地 LLM 处理一份申报文件，并解析生成的 JSON 输出。


# %%
def extract_events_llm(filing: dict) -> list[EventQuadruple]:
    """使用 Qwen2.5-7B-Instruct 抽取事件。"""
    text = build_event_prompt(filing)
    inputs = LLM_TOKENIZER([text], return_tensors="pt").to("cuda")
    options = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": DO_SAMPLE,
        "pad_token_id": LLM_TOKENIZER.eos_token_id,
    }
    if DO_SAMPLE:
        options["temperature"] = 0.1
    with torch.inference_mode():
        outputs = LLM_MODEL.generate(**inputs, **options)
    response = LLM_TOKENIZER.decode(
        outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    events = parse_event_response(response, filing)
    if not events:
        raise ValueError(
            f"No structured events were extracted for {filing['cik']}_{filing['filing_date']}"
        )
    return events


# %% [markdown]
# <a id="batch-extraction"></a>
#
# ### 批量抽取
#
# 在一次前向传递中处理多份申报文件，将逐 token 的 GPU 开销分摊到整个批次。本 Notebook 使用
# `BATCH_SIZE=4`，不对顺序抽取进行基准比较。


# %%
def extract_events_batch(filings: list[dict]) -> list[ExtractionResult]:
    """为每份输入申报文件抽取事件，并明确记录其处理结果。"""
    prompts = [build_event_prompt(filing, max_chars=4000) for filing in filings]
    model_inputs = LLM_TOKENIZER(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096
    ).to("cuda")
    generation_options = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": DO_SAMPLE,
        "pad_token_id": LLM_TOKENIZER.pad_token_id,
    }
    if DO_SAMPLE:
        generation_options["temperature"] = 0.1
    with torch.inference_mode():
        generated_ids = LLM_MODEL.generate(**model_inputs, **generation_options)
    results = []
    for i, (input_ids, output_ids) in enumerate(
        zip(model_inputs.input_ids, generated_ids, strict=False)
    ):
        generated = output_ids[len(input_ids) :]
        response = LLM_TOKENIZER.decode(generated, skip_special_tokens=True)
        try:
            events = parse_event_response(response, filings[i])
            status = "parsed" if events else "zero_events"
            results.append(ExtractionResult(filings[i]["accession_no"], status, events))
        except (ValueError, KeyError) as exc:
            results.append(
                ExtractionResult(filings[i]["accession_no"], "parse_failure", error=str(exc))
            )
    return results


# %% [markdown]
# <a id="batch-iterator"></a>
#
# ### 批次迭代器
#
# 将申报文件切分为适合 GPU 处理的小组后再发送给模型。


# %%
def batched(iterable, n: int):
    """依次从可迭代对象中生成大小为 n 的数据块。"""
    items = list(iterable)
    for i in range(0, len(items), n):
        yield items[i : i + n]


# %% [markdown]
# <a id="5-checkrules-validation"></a>
#
# ## 5. CheckRules 验证
#
# 根据模式规则验证抽取结果。


# %%
def check_rules(event: EventQuadruple) -> CheckRulesResult:
    """根据声明的图模式验证一个抽取事件。"""
    violations = []
    suggestions = []

    if not event.subject:
        violations.append("Subject is empty")
    if not event.object:
        violations.append("Object is empty")
    if len(event.subject.split()) > MAX_ENTITY_WORDS:
        violations.append(f"Subject '{event.subject}' exceeds {MAX_ENTITY_WORDS} words")
        suggestions.append("Manual review required for long subject")

    if event.subject != event.subject.upper() or event.subject.startswith(("THE ", "A ", "AN ")):
        violations.append(f"Subject '{event.subject}' not properly formatted")
        suggestions.append(f"Normalize to: '{event.subject.upper()}'")

    # 检查客体
    if len(event.object.split()) > MAX_ENTITY_WORDS:
        violations.append(f"Object '{event.object}' exceeds {MAX_ENTITY_WORDS} words")
        suggestions.append("Manual review required for long object")

    if event.object != event.object.upper() or event.object.startswith(("THE ", "A ", "AN ")):
        violations.append(f"Object '{event.object}' not properly formatted")
        suggestions.append(f"Normalize to: '{event.object.upper()}'")

    # 检查关系
    if event.relation not in VALID_RELATIONS:
        violations.append(f"Relation '{event.relation}' not in valid set")
        suggestions.append(f"Valid relations: {sorted(VALID_RELATIONS)}")
    if event.meta_entity not in META_TYPES:
        violations.append(f"Meta entity '{event.meta_entity}' not in valid set")
    try:
        date.fromisoformat(event.timestamp)
    except ValueError:
        violations.append(f"Timestamp '{event.timestamp}' is not an ISO date")

    return CheckRulesResult(
        is_valid=len(violations) == 0, violations=violations, suggestions=suggestions
    )


# %% [markdown]
# <a id="6-deterministic-schema-normalization"></a>
#
# ## 6. 确定性模式规范化
#
# 规范化格式错误，然后将仍未解决的模式错误交由复核。


# %% [markdown]
# <a id="validator"></a>
#
# ### 验证器
#
# 验证器会报告模式违反情况，但不会判断抽取出的事实是否得到申报文本支持。


# %%
def validate_event(event: EventQuadruple) -> CheckRulesResult:
    """识别违反模式的情况。"""
    return check_rules(event)


# %% [markdown]
# <a id="normalizer"></a>
#
# ### 规范化器
#
# 规范化器以确定性方式修正格式问题：转换为大写并删除开头的冠词。
# 它不会改写关系、日期、事件类别或语义内容。


# %%
def normalize_event(event: EventQuadruple) -> EventQuadruple:
    """规范化实体格式，不改变事件语义。"""
    corrected = EventQuadruple(
        event_id=event.event_id,
        subject=event.subject,
        relation=event.relation,
        object=event.object,
        timestamp=event.timestamp,
        public_date=event.public_date,
        extraction_date=event.extraction_date,
        meta_entity=event.meta_entity,
        source_cik=event.source_cik,
        source_accession_no=event.source_accession_no,
    )

    # 修正格式问题
    corrected.subject = corrected.subject.upper()
    corrected.object = corrected.object.upper()

    # 删除冠词
    for article in ["THE ", "A ", "AN "]:
        if corrected.subject.startswith(article):
            corrected.subject = corrected.subject[len(article) :]
        if corrected.object.startswith(article):
            corrected.object = corrected.object[len(article) :]

    return corrected


# %% [markdown]
# <a id="validation-boundary"></a>
#
# ### 验证边界
#
# 只进行一次规范化。仍未通过验证的事件会从图中排除，并保留在待解决集合中供复核。


# %%
def normalize_and_validate(
    events: list[EventQuadruple],
) -> tuple[list[EventQuadruple], list[EventQuadruple], dict[str, int]]:
    """返回已接受和未解决的事件，并附带守恒统计量。"""
    stats = {"initial_valid": 0, "normalized_valid": 0, "normalized_events": 0}
    accepted = []
    unresolved = []
    for event in events:
        result = validate_event(event)
        if result.is_valid:
            stats["initial_valid"] += 1
            accepted.append(event)
            continue
        normalized = normalize_event(event)
        if normalized.to_dict() != event.to_dict():
            stats["normalized_events"] += 1
        final_result = validate_event(normalized)
        if final_result.is_valid:
            stats["normalized_valid"] += 1
            accepted.append(normalized)
        else:
            unresolved.append(normalized)
    if len(events) != len(accepted) + len(unresolved):
        raise RuntimeError("Event validation did not conserve extracted events.")
    return accepted, unresolved, stats


# %% [markdown]
# <a id="7-run-batch-extraction-pipeline"></a>
#
# ## 7. 运行批量抽取流水线

# %%
print("=" * 60)
print("BATCH EVENT EXTRACTION")
print("=" * 60)

start_time = time.time()
all_events = []
extraction_results = []

for batch_idx, batch in enumerate(batched(filing_data, BATCH_SIZE)):
    batch_results = extract_events_batch(batch)
    extraction_results.extend(batch_results)
    batch_event_count = sum(len(result.events) for result in batch_results)
    all_events.extend(event for result in batch_results for event in result.events)
    print(f"Batch {batch_idx + 1}: {len(batch)} filings, {batch_event_count} events")

elapsed = time.time() - start_time
outcome_counts = {
    status: sum(result.status == status for result in extraction_results)
    for status in ("parsed", "zero_events", "parse_failure")
}
if len(extraction_results) != len(filing_data):
    raise RuntimeError("Filing extraction did not preserve positional accounting.")
print(f"\nExtraction completed in {elapsed:.1f}s")
print(f"Initial extraction: {len(all_events)} events")
print(f"Filing outcomes: {outcome_counts}")

# 应用确定性模式规范化。
accepted_events, unresolved_events, validation_stats = normalize_and_validate(all_events)

print("\nSchema validation:")
print(f"  Initially valid: {validation_stats['initial_valid']}")
print(f"  Normalized events: {validation_stats['normalized_events']}")
print(f"  Valid after normalization: {validation_stats['normalized_valid']}")
print(f"  Unresolved for manual review: {len(unresolved_events)}")

# %% [markdown]
# **解读**：模式验证和语义准确性是两个不同的问题。确定性规范化器会修正大小写并删除开头的
# 冠词。实体过长、关系无效、日期无效或类别无效的事件仍会保持未解决状态，不会进入图中。要确认
# 已接受的事件是否得到申报文本支持，需要另行开展带标签的审计。

# %% [markdown]
# <a id="8-graph-statistics"></a>
#
# ## 8. 图统计

# %%
# 分析抽取出的事件
companies = set()
persons = set()
acquisitions = []
appointments = []

for event in accepted_events:
    if event.relation == "ACQUIRED":
        acquisitions.append(event)
        companies.add(event.subject)
        companies.add(event.object)
    elif event.relation == "APPOINTED":
        appointments.append(event)
        companies.add(event.subject)
        persons.add(event.object)
    elif event.relation in {"ANNOUNCED", "VALUED_AT"}:
        companies.add(event.subject)

# 事件类型分布
event_types = {}
for event in accepted_events:
    meta = event.meta_entity or "UNKNOWN"
    event_types[meta] = event_types.get(meta, 0) + 1

print("=" * 50)
print("8-K EVENT GRAPH STATISTICS")
print("=" * 50)
print(f"Schema-valid events:      {len(accepted_events)}")
print(f"Unresolved events:        {len(unresolved_events)}")
print(f"Unique companies:         {len(companies)}")
print(f"Unique persons:           {len(persons)}")
print(f"Acquisition events:       {len(acquisitions)}")
print(f"Appointment events:       {len(appointments)}")
print()
print("Event Type Distribution:")
for event_type, count in sorted(event_types.items()):
    print(f"  {event_type}: {count}")

# %% [markdown]
# <a id="event-type-distribution"></a>
#
# ### 事件类型分布
#
# 可视化抽取出的事件类型构成，以及每家公司的事件数量。

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

# 面板 (a)：事件类型分布
if event_types:
    types = list(event_types.keys())
    counts = list(event_types.values())
    axes[0].bar(types, counts, color=COLORS["blue"])
    axes[0].set_ylabel("Count")
    axes[0].set_title("Events by category", loc="left")
    axes[0].tick_params(axis="x", rotation=30)
    for i, (t, c) in enumerate(zip(types, counts)):
        axes[0].text(i, c + 0.2, str(c), ha="center", fontweight="bold")

# 面板 (b)：每家公司的事件数量
if companies:
    company_counts = {}
    for event in accepted_events:
        company_counts[event.subject] = company_counts.get(event.subject, 0) + 1
    sorted_cos = sorted(company_counts.items(), key=lambda item: (-item[1], item[0]))[:12]
    names = [textwrap.fill(name, width=22) for name, _ in sorted_cos]
    cnts = [c for _, c in sorted_cos]
    axes[1].barh(range(len(names)), cnts, color=COLORS["amber"])
    axes[1].set_yticks(range(len(names)))
    axes[1].set_yticklabels(names, fontsize=8)
    axes[1].set_xlabel("Events Extracted")
    axes[1].set_title("Events per company", loc="left")
    axes[1].invert_yaxis()

dominant_type, dominant_count = max(event_types.items(), key=lambda item: (item[1], item[0]))
dominant_label = dominant_type.replace("_", " ").title()
add_message_title(
    axes[0],
    "Extracted event categories, and who they name",
    subtitle=f"{MODEL_NAME} over the fixed staged 8-K cohort; schema-valid events only",
)
show_with_alt(
    fig,
    f"Two panels. The left bar chart counts {len(accepted_events)} schema-valid events "
    f"across {len(event_types)} categories, the tallest being {dominant_label} at "
    f"{dominant_count}. The right horizontal bar chart shows the "
    f"{len(names)} companies named in the most events, the longest being "
    f"{sorted_cos[0][0]} at {sorted_cos[0][1]} events.",
)

# %% [markdown]
# **发现**：该图描述的是固定申报文件样本，而不是全部 8-K 事件总体。类别总数取决于抽样的
# 申报文件和模型抽取结果。上方未解决事件的数量才是需要复核的正确范围；通过模式验证的输出
# 不能视作语义层面的真实标签。

# %% [markdown]
# <a id="9-neo4j-loading"></a>
#
# ## 9. 加载到 Neo4j
#
# 通过真实数据库连接将事件加载到 Neo4j。


# %% [markdown]
# <a id="batch-neo4j-loader"></a>
#
# ### Neo4j 批量加载器
#
# 使用 Cypher `UNWIND` 按批次（默认 500，可配置）加载事件。相比逐条执行 `CREATE` 语句，这种
# 方式快几个数量级，因为它分摊了网络往返和事务开销。


# %%
def load_event_batches(
    session,
    events: list[EventQuadruple],
    batch_size: int,
    query: str,
    mapper,
) -> None:
    """使用 UNWIND 加载一种关系类型；任何写入错误都会导致失败。"""
    for batch in batched(events, batch_size):
        session.run(query, batch=[mapper(event) for event in batch]).consume()


# %%
APPOINTMENT_LOAD_QUERY = """
UNWIND $batch AS row
MERGE (c:Company {name: row.subject})
MERGE (p:Person {name: row.object})
MERGE (c)-[r:APPOINTED {event_id: row.event_id}]->(p)
SET r.run_id = row.run_id,
    r.event_time = date(row.timestamp),
    r.public_time = date(row.public_date),
    r.extraction_time = datetime(row.extraction_time),
    r.source_accession_no = row.source_accession_no
"""


# %%
ACQUISITION_LOAD_QUERY = """
UNWIND $batch AS row
MERGE (acquirer:Company {name: row.subject})
MERGE (target:Company {name: row.object})
MERGE (acquirer)-[r:ACQUIRED {event_id: row.event_id}]->(target)
SET r.run_id = row.run_id,
    r.event_time = date(row.timestamp),
    r.public_time = date(row.public_date),
    r.extraction_time = datetime(row.extraction_time),
    r.source_accession_no = row.source_accession_no
"""


# %%
ANNOUNCEMENT_LOAD_QUERY = """
UNWIND $batch AS row
MERGE (c:Company {name: row.subject})
MERGE (e:Event {event_id: row.event_id})
SET e.type = row.meta, e.description = row.object, e.run_id = row.run_id
MERGE (c)-[r:ANNOUNCED {event_id: row.event_id}]->(e)
SET r.run_id = row.run_id,
    r.event_time = date(row.timestamp),
    r.public_time = date(row.public_date),
    r.extraction_time = datetime(row.extraction_time),
    r.source_accession_no = row.source_accession_no
"""


# %%
VALUATION_LOAD_QUERY = """
UNWIND $batch AS row
MERGE (c:Company {name: row.subject})
MERGE (a:Amount {amount_id: row.event_id})
SET a.value_text = row.object, a.run_id = row.run_id
MERGE (c)-[r:VALUED_AT {event_id: row.event_id}]->(a)
SET r.run_id = row.run_id,
    r.event_time = date(row.timestamp),
    r.public_time = date(row.public_date),
    r.extraction_time = datetime(row.extraction_time),
    r.source_accession_no = row.source_accession_no
"""


# %% [markdown]
# <a id="event-load-specs"></a>
#
# ### 事件加载规范
#
# 将每种事件关系与其 UNWIND 查询、行映射器和计数器更新配对。


# %%
def _base_event_row(event):
    """将事件映射为各类事件共用的 Neo4j 基本参数字典。"""
    return {
        "subject": event.subject,
        "object": event.object,
        "timestamp": event.timestamp,
        "public_date": event.public_date or event.timestamp,
        "extraction_time": EXTRACTION_TIME,
        "event_id": event.event_id,
        "run_id": RUN_ID,
        "source_accession_no": event.source_accession_no,
    }


# %%
EVENT_LOAD_SPECS = [
    ("APPOINTED", APPOINTMENT_LOAD_QUERY, _base_event_row),
    ("ACQUIRED", ACQUISITION_LOAD_QUERY, _base_event_row),
    (
        "ANNOUNCED",
        ANNOUNCEMENT_LOAD_QUERY,
        lambda event: {**_base_event_row(event), "meta": event.meta_entity or "EVENT"},
    ),
    ("VALUED_AT", VALUATION_LOAD_QUERY, _base_event_row),
]


# %% [markdown]
# <a id="batch-neo4j-loader-1"></a>
#
# ### Neo4j 批量加载器
#
# 使用专用的 UNWIND 模板加载每种事件类型，同时让编排单元保持简短易读。


# %%
def graph_counts(session) -> dict[str, int]:
    """返回本次抽取运行对应的关系数量。"""
    rows = session.run(
        "MATCH ()-[r]->() WHERE r.run_id = $run_id "
        "RETURN type(r) AS relation, count(r) AS count ORDER BY relation",
        run_id=RUN_ID,
    )
    return {row["relation"]: row["count"] for row in rows}


# %%
def load_events_to_neo4j(events: list[EventQuadruple], batch_size: int = 500) -> dict:
    """以幂等方式加载一次抽取运行，并绑定其图快照。"""
    with NEO4J_DRIVER.session() as session:
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Company) REQUIRE c.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Person) REQUIRE p.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Event) REQUIRE e.event_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (a:Amount) REQUIRE a.amount_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:GraphSnapshot) REQUIRE s.run_id IS UNIQUE",
        ]
        for constraint in constraints:
            session.run(constraint).consume()
        for relation, query, mapper in EVENT_LOAD_SPECS:
            relation_events = [event for event in events if event.relation == relation]
            load_event_batches(session, relation_events, batch_size, query, mapper)
        counts = graph_counts(session)
        snapshot = {
            "run_id": RUN_ID,
            # 05 也会为 13F 图写入 GraphSnapshot。需要此快照的使用者必须明确指定，不能直接取排序最靠前的节点。
            "snapshot_kind": "8k_events",
            "source_sha256": SOURCE_SHA256,
            "source_rows": SOURCE_ROWS,
            "unique_source_filings": UNIQUE_SOURCE_FILINGS,
            "selected_filings": len(filing_data),
            "selected_accessions_sha256": SELECTED_ACCESSIONS_SHA256,
            "model": MODEL_NAME,
            "model_revision": MODEL_REVISION,
            "decoding": "greedy" if not DO_SAMPLE else "sampled_temperature_0.1",
            "extraction_time": EXTRACTION_TIME,
            "raw_events": len(all_events),
            "accepted_events": len(accepted_events),
            "unresolved_events": len(unresolved_events),
            "parse_failures": outcome_counts["parse_failure"],
            "zero_event_filings": outcome_counts["zero_events"],
            "relationship_counts_json": json.dumps(counts, sort_keys=True),
        }
        session.run(
            "MERGE (s:GraphSnapshot {run_id: $run_id}) SET s += $snapshot",
            run_id=RUN_ID,
            snapshot=snapshot,
        ).consume()
    return counts


# %%
# 加载两次，并断言第二次运行不会创建重复关系。
expected_counts = {
    relation: sum(event.relation == relation for event in accepted_events)
    for relation in RELATIONSHIP_TYPES
}
expected_counts = {key: value for key, value in expected_counts.items() if value}
neo4j_stats = load_events_to_neo4j(accepted_events)
replay_stats = load_events_to_neo4j(accepted_events)
if neo4j_stats != expected_counts or replay_stats != expected_counts:
    raise RuntimeError(
        f"Neo4j write mismatch: expected {expected_counts}, "
        f"first {neo4j_stats}, replay {replay_stats}"
    )
print(f"Neo4j relationship counts: {neo4j_stats}")
print("Idempotent replay: PASS")

# %% [markdown]
# <a id="10-example-temporal-queries"></a>
#
# ## 10. 时序查询示例

# %%
print("=" * 50)
print("EXAMPLE TEMPORAL QUERIES")
print("=" * 50)

temporal_queries = {
    "Find recent executive appointments": """
MATCH (c:Company)-[a:APPOINTED]->(p:Person)
WHERE a.run_id = $run_id AND a.event_time > date() - duration('P90D')
RETURN c.name, p.name, a.event_time
ORDER BY a.event_time DESC
""",
    "Find acquisition networks": """
MATCH path = (acquirer:Company)-[rels:ACQUIRED*1..3]->(target:Company)
WHERE ALL(r IN rels WHERE r.run_id = $run_id)
RETURN acquirer.name, [n IN nodes(path) | n.name] AS chain
""",
    "Find companies with both acquisitions and exec changes": """
MATCH (c:Company)-[a:ACQUIRED]->(target)
MATCH (c)-[e:APPOINTED]->(p:Person)
WHERE a.run_id = $run_id AND e.run_id = $run_id
RETURN c.name, COUNT(DISTINCT target) AS acquisitions, COUNT(DISTINCT p) AS new_execs
""",
}

for name, query in temporal_queries.items():
    print(f"\n-- {name} --")
    print(query.strip())

# %% [markdown]
# <a id="11-summary-statistics"></a>
#
# ## 11. 汇总统计

# %%
# 计算验证指标。
initial_valid_rate = validation_stats["initial_valid"] / len(all_events) * 100 if all_events else 0
final_valid_rate = len(accepted_events) / len(all_events) * 100 if all_events else 0

# %%
summary_stats = {
    "Metric": [
        "Filings processed",
        "Raw events extracted",
        "Schema-valid events",
        "Unresolved events",
        "Parse failures",
        "Executive changes",
        "Acquisitions",
        "Unique companies",
        "Unique persons",
        "Initial validation rate",
        "Post-normalization validation rate",
        "Neo4j relationships",
    ],
    "Value": [
        str(len(filing_data)),
        str(len(all_events)),
        str(len(accepted_events)),
        str(len(unresolved_events)),
        str(outcome_counts["parse_failure"]),
        str(len(appointments)),
        str(len(acquisitions)),
        str(len(companies)),
        str(len(persons)),
        f"{initial_valid_rate:.1f}%",
        f"{final_valid_rate:.1f}%",
        str(sum(neo4j_stats.values())),
    ],
}

summary_df = pl.DataFrame(summary_stats)
print("\n" + "=" * 50)
print("NOTEBOOK RESULTS FOR CHAPTER 23.6")
print("=" * 50)
print(summary_df)

# %% [markdown]
# **解读**：该表展示固定 50 份申报文件样本的完整核算范围。每份申报文件都会被解析、明确标记为
# 未产生事件，或记录为解析失败。每个已解析事件要么在通过模式验证后被接受，要么保留待复核。
# 这些描述性计数不衡量语义精确率或下游预测价值。

# %% [markdown]
# <a id="12-verification"></a>
#
# ## 12. 验证

# %%
print("\n" + "=" * 50)
print("NOTEBOOK EXECUTION COMPLETE")
print("=" * 50)
print(f"Mode: Preloaded 8-K data ({len(filing_data)} filings)")
print("Data source: load_sec_filings('8-K', universe='sp100')")
print(f"LLM: {MODEL_NAME} (GPU)")
print("Neo4j: Connected")
print(f"Filings: {len(filing_data)}")
print(f"Raw events: {len(all_events)}")
print(f"Accepted events: {len(accepted_events)}")
print(f"Unresolved events: {len(unresolved_events)}")
print(f"Validation improvement: {initial_valid_rate:.1f}% -> {final_valid_rate:.1f}%")
print(f"Graph run: {RUN_ID}")
print("Deterministic schema normalization completed.")
completion_record = {
    "source_rows": SOURCE_ROWS,
    "unique_source_filings": UNIQUE_SOURCE_FILINGS,
    "source_sha256": SOURCE_SHA256,
    "selected_filings": len(filing_data),
    "selected_accessions_sha256": SELECTED_ACCESSIONS_SHA256,
    "model": MODEL_NAME,
    "model_revision": MODEL_REVISION,
    "gpu": torch.cuda.get_device_name(0),
    "run_id": RUN_ID,
    "raw_events": len(all_events),
    "accepted_events": len(accepted_events),
    "unresolved_events": len(unresolved_events),
    "filing_outcomes": outcome_counts,
    "relationship_counts": neo4j_stats,
}
print(f"COMPLETION_RECORD={json.dumps(completion_record, sort_keys=True)}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **使用 CheckRules 进行结构化提示**：在 LLM 系统提示词中直接嵌入模式约束，同时通过明确
#    核算确保每份申报文件和每个解析出的事件均有记录。
# 2. **确定性规范化**：只修正实体格式。关系、日期或类别不受支持时，会保留待复核，而非悄悄
#    改写。
# 3. **批量推理**（每次前向传递处理多份申报文件）可将逐 token 的 GPU 开销分摊到整个批次；
#    本 Notebook 只运行一种配置（`BATCH_SIZE=4`），并不测量相对于顺序抽取的提速幅度。
# 4. **Neo4j UNWIND 批量加载**可以分摊网络往返和事务开销。稳定的事件标识和运行标识使重复
#    加载具备幂等性，并将图绑定到一个 `GraphSnapshot`。
# 5. **事件图上的时序 Cypher 查询**可以直接在查询语言中表达多跳连接（例如“2024 年第三季度
#    同时发生收购和高管变动的公司”）；本 Notebook 不与向量检索基线进行基准比较。
#
# **下一步**：`07_dynamic_kg_temporal` 会使用这个准确的图快照，追踪已披露事件如何随时间变得
# 可用。
