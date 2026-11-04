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
# <a id="building-a-supply-chain-knowledge-graph-at-scale"></a>
#
# # 大规模构建供应链知识图谱
#
# **第 23 章：金融 AI 知识图谱**
#
# **Docker 镜像**：`ml4t`
#
# > **需要 Neo4j**：默认生产输入为仓库中已提交的 Qwen2.5 抽取缓存，默认路径无需 GPU：
# > ```bash
# > docker compose --profile kg up -d neo4j
# > docker compose run --rm ml4t python 23_knowledge_graphs/02_supply_chain_kg_construction.py
# > ```
# > 设置 `RERUN_EXTRACTION=True` 可重新生成缓存，但需要 CUDA GPU 和 `ml4t-gpu` 镜像。
#
#
# 本 Notebook 演示如何基于 SEC 10-K 申报文件大规模构建知识图谱：从 S&P 100 公司中
# 抽取供应链和竞争关系，并将其加载到 Neo4j 图数据库中。
#
# **学习目标**：
# - 使用本地 LLM（Qwen2.5-7B-Instruct）构建关系抽取流程。
# - 设计实体解析步骤，统一不同申报文件中的名称。
# - 使用高效的批量 UNWIND 查询将抽取出的三元组加载到 Neo4j。
# - 以网络图可视化供应链集中风险。
#
# **书中对应内容**：第 23 章第 23.2 节（构建金融知识图谱）
#
# **前置条件**：先运行 `01_sp100_sec_download` 下载 SEC 申报文件。需要运行中的
# Neo4j 实例。重新生成缓存还需要 RTX 级别的 GPU。

# %%
"""从 SEC 10-K 申报文件中抽取供应链关系。"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections import Counter
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import torch

from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["parameters"]
# 生产默认参数。测试时由 Papermill 覆盖。
# 准备好的 SP100 10-K 语料包含 101 家公司的 601 份申报文件，年份为 2020–2025。
# 当 RERUN_EXTRACTION 为 True 时，MAX_COMPANIES 会限制送入 LLM 的公司数，保留字母
# 顺序最前面的 N 个标的的全部申报文件。使用缓存时该参数不起作用，因为其中的三元组
# 是基于完整语料抽取的。
MAX_COMPANIES = 0
LLM_BATCH_SIZE = 2  # 每个 GPU 批次的文本数量（Qwen2.5-7B 约占 14 GB；24 GB GPU 设为 2 可留出余量）
RERUN_EXTRACTION = False  # 设为 True 可强制重新执行 LLM 抽取；False 则加载三元组缓存

# 仅在明确要求重新生成缓存时，使用本地 HuggingFace 检查点。
#   默认：Qwen/Qwen2.5-7B-Instruct（fp16 约 14 GB，可轻松适配 24 GB GPU）。
#   备选：Qwen/Qwen3-8B（fp16 约 16 GB；支持原生思维模式）。
# 仅在使用 Qwen3 系列模型时设置 ENABLE_THINKING=True；Qwen2.5 会忽略该设置。
# ENABLE_THINKING=True 时，将 MAX_NEW_TOKENS 增至约 2048（思维链会消耗 token）。
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
ENABLE_THINKING = False
MAX_NEW_TOKENS = 512
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="1-infrastructure-detection"></a>
#
# ## 1. 检测基础设施
#
# 自动检测 GPU 和 Neo4j 是否可用。

# %%
GPU_AVAILABLE = torch.cuda.is_available()
print(f"GPU available: {GPU_AVAILABLE}")
if GPU_AVAILABLE:
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# 连接 Neo4j
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

from neo4j import GraphDatabase

NEO4J_DRIVER = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
NEO4J_DRIVER.verify_connectivity()
print(f"Neo4j connected: {NEO4J_URI}")

# %% [markdown]
# <a id="2-load-llm-for-batch-extraction"></a>
#
# ## 2. 加载 LLM 以进行批量抽取
#
# 加载 Qwen2.5-7B-Instruct 以抽取关系。模型会保留在内存中，从而高效处理批次。

# %%
LLM_MODEL = None
LLM_TOKENIZER = None
BATCH_SIZE = LLM_BATCH_SIZE

_cache_path = get_chapter_dir(23) / "output" / "supply_chain_cache" / "extracted_triples.parquet"
_need_llm = RERUN_EXTRACTION or not _cache_path.exists()

if _need_llm and GPU_AVAILABLE:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        print(f"Loading {MODEL_NAME} for batch extraction...")
        # MODEL_NAME 来自参数单元（可通过 Papermill 覆盖）。
        LLM_TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left")
        if LLM_TOKENIZER.pad_token is None:
            LLM_TOKENIZER.pad_token = LLM_TOKENIZER.eos_token

        LLM_MODEL = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float16,
            device_map="cuda",
        )
        print(f"Model loaded: {MODEL_NAME}")
        print(f"Batch size: {BATCH_SIZE}")
    except Exception as e:
        raise RuntimeError(f"Could not load {MODEL_NAME} on CUDA") from e
elif not _need_llm:
    print("Using the validated extraction cache; Qwen is not loaded")
else:
    raise RuntimeError("Cache regeneration requires a CUDA GPU")

# %% [markdown]
# <a id="3-data-loading"></a>
#
# ## 3. 加载数据
#
# 加载由下载脚本预先获取的 S&P 100 申报文件。本 Notebook 现在要求使用真实的预备
# 申报文件，不会回退到演示数据集。

# %%
from data import load_sec_filings

# %%
filings_df = load_sec_filings("10-K", universe="sp100")
required_filing_columns = {
    "symbol",
    "company_name",
    "form",
    "filing_date",
    "accession_no",
    "year",
    "text",
    "text_length",
}
assert required_filing_columns <= set(filings_df.columns)
assert filings_df.filter(
    pl.any_horizontal(pl.col(list(required_filing_columns)).is_null())
).is_empty()
assert filings_df.select(pl.struct(["symbol", "accession_no"]).is_duplicated().sum()).item() == 0
assert filings_df.filter(pl.col("text").str.len_chars() != pl.col("text_length")).is_empty()
print(f"Loaded {len(filings_df)} 10-K filings via load_sec_filings()")

# 仅当 LLM 用于生成三元组时才对数据抽样，以控制 Qwen 的运行时间。若使用缓存路径，
# 已提交的三元组来自完整语料；此时再抽样会使所有图表都标注为来自一份并未生成这些
# 三元组的语料。
if MAX_COMPANIES > 0 and RERUN_EXTRACTION:
    keep = sorted(filings_df["symbol"].unique().to_list())[:MAX_COMPANIES]
    filings_df = filings_df.filter(pl.col("symbol").is_in(keep))
    print(
        f"Subset to MAX_COMPANIES={MAX_COMPANIES}: {len(filings_df)} filings "
        f"across {filings_df['symbol'].n_unique()} companies"
    )
elif MAX_COMPANIES > 0:
    print(
        f"MAX_COMPANIES={MAX_COMPANIES} ignored: RERUN_EXTRACTION is False, and the "
        "cached triples were extracted from the full corpus"
    )

# 显示摘要
print(f"\nCompanies: {filings_df['symbol'].n_unique()}")
print(f"Filings: {len(filings_df)}")
if "year" in filings_df.columns:
    years = filings_df["year"].unique().sort().to_list()
    print(f"Years: {years}")

# %% [markdown]
# <a id="4-relationship-schema"></a>
#
# ## 4. 关系模式
#
# 定义知识图谱模式。每条抽取出的关系都是主语—谓语—宾语三元组，并限定为三种金融
# 关系类型之一。

# %% [markdown]
# <a id="triple-dataclass"></a>
#
# ### 三元组数据类
#
# 用于存储单条知识图谱边的轻量容器。`to_dict()` 方法支持批量序列化，以供 Neo4j
# UNWIND 加载使用。


# %%
@dataclass
class Triple:
    """主语—谓语—宾语关系。"""

    subject: str
    predicate: str
    object: str

    def to_dict(self) -> dict:
        return {"subject": self.subject, "predicate": self.predicate, "object": self.object}


# %%
RELATIONSHIP_TYPES = ["HAS_SUPPLIER", "COMPETES_WITH", "HAS_CUSTOMER"]

EXTRACTION_PROMPT = """You are a financial analyst extracting business relationships from SEC 10-K filings.

Extract ONLY the following relationship types:
1. HAS_SUPPLIER: Company depends on another entity for components/services
2. COMPETES_WITH: Company competes with another entity in a market
3. HAS_CUSTOMER: Company sells to another entity (if mentioned)

Output format: JSON array of objects with keys "subject", "predicate", "object"
- subject: The company name (use full official name)
- predicate: One of HAS_SUPPLIER, COMPETES_WITH, HAS_CUSTOMER
- object: The related entity name (abbreviated, e.g., "TSMC" not full name)

RULES:
- Extract ONLY explicitly stated relationships
- Entity names should be ≤5 words
- Normalize common names (TSMC, Foxconn, Samsung, etc.)

Example:
[{"subject": "Apple Inc.", "predicate": "HAS_SUPPLIER", "object": "TSMC"}]
"""

# %% [markdown]
# <a id="5-batch-llm-extraction"></a>
#
# ## 5. LLM 批量抽取
#
# 并行处理多份文档以提高吞吐量。该流程在一次前向传递中将一批申报文本输入 LLM，再
# 将 JSON 输出解析为结构化三元组。

# %% [markdown]
# <a id="batch-extraction-function"></a>
#
# ### 批量抽取函数
#
# 核心抽取函数：在一次批量前向传递中将多份申报文本输入 LLM。

# %% [markdown]
# <a id="prompt-builder"></a>
#
# ### 提示构造器
#
# 为单份申报文件构造聊天格式的提示，使批量抽取单元只需关注分词、生成和 JSON 解析。


# %%
def build_batch_prompt(text: str, company_name: str) -> str:
    """为一份申报文件创建聊天格式的抽取提示。"""
    user_prompt = f"""Company: {company_name}

SEC 10-K Filing Text:
{text[:6000]}

Extract all business relationships. Output ONLY valid JSON array."""
    messages = [
        {"role": "system", "content": EXTRACTION_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    # Qwen2.5 会忽略 enable_thinking；明确选择 Qwen3 时才会使用该参数。
    return LLM_TOKENIZER.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=ENABLE_THINKING,
    )


# %% [markdown]
# <a id="batch-extraction-function-1"></a>
#
# ### 批量抽取函数
#
# 将一批提示输入 LLM，解码生成文本，并将每个响应解析为结构化三元组。


# %%
def extract_relationships_batch(texts: list[str], company_names: list[str]) -> list[list[Triple]]:
    """
    在一个批次中从多段文本抽取关系。

    使用批量生成提高 GPU 利用率。
    """
    if LLM_MODEL is None or LLM_TOKENIZER is None:
        raise RuntimeError(
            "GPU-backed Qwen2.5-7B extraction is required. The sample-triple "
            "fallback has been removed."
        )

    model_inputs = LLM_TOKENIZER(
        [
            build_batch_prompt(text, company_name)
            for text, company_name in zip(texts, company_names, strict=False)
        ],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=4096,
    ).to("cuda")

    with torch.no_grad():
        generated_ids = LLM_MODEL.generate(
            **model_inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=LLM_TOKENIZER.pad_token_id,
        )

    # 解码响应
    results = []
    for i, (input_ids, output_ids) in enumerate(
        zip(model_inputs.input_ids, generated_ids, strict=False)
    ):
        # 仅保留生成的 token
        generated = output_ids[len(input_ids) :]
        response = LLM_TOKENIZER.decode(generated, skip_special_tokens=True)

        # 解析 JSON
        triples = _parse_json_triples(response, company_names[i])
        results.append(triples)

    return results


# %% [markdown]
# <a id="json-response-parser"></a>
#
# ### JSON 响应解析器
#
# 从 LLM 输出中提取 JSON 数组，并处理常见格式问题（前导文本、尾随内容）。仅保留谓语
# 类型有效的三元组。


# %%
def _parse_json_triples(response: str, company_name: str) -> list[Triple]:
    """将 JSON 响应解析为 Triple 对象。"""
    # 若存在则去掉 Qwen3 思维块（Qwen2.5 不会生成此类内容）。
    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    try:
        start_idx = response.find("[")
        end_idx = response.rfind("]") + 1
        if start_idx >= 0 and end_idx > start_idx:
            json_str = response[start_idx:end_idx]
            extracted = json.loads(json_str)
            return [
                Triple(
                    subject=item.get("subject", company_name),
                    predicate=item.get("predicate", ""),
                    object=item.get("object", ""),
                )
                for item in extracted
                if item.get("predicate") in RELATIONSHIP_TYPES
            ]
    except (json.JSONDecodeError, KeyError):
        pass
    return []


# %% [markdown]
# <a id="batch-iterator-utility"></a>
#
# ### 批次迭代工具
#
# 简单的分块辅助函数，以适合 GPU 的批次大小处理申报文件。


# %%
def batched(iterable, n: int) -> Generator:
    """从可迭代对象中依次生成大小为 n 的片段。"""
    items = list(iterable)
    for i in range(0, len(items), n):
        yield items[i : i + n]


# %% [markdown]
# <a id="6-extract-relationships"></a>
#
# ## 6. 抽取关系
#
# 已保留的数据生成运行使用 Qwen2.5-7B-Instruct 按每批 2 份处理了 601 份申报文件。
# 在 NVIDIA RTX 3090 上约耗时 27 分钟，使用约 14 GB 显存。不支持通过 CPU 重新生成
# 生产数据。
#
# **预计算缓存**：仓库附带从公开 SEC EDGAR 10-K 申报文件中抽取的缓存结果
# (`output/supply_chain_cache/extracted_triples.parquet`，11 KB)。其 Parquet 文件及
# 配套元数据与完整数据生成产物一同提交。无需 GPU 即可探索图分析、Neo4j 加载和可视化
# 部分。
#
# 若需自行运行完整 LLM 抽取：
# ```python
# RERUN_EXTRACTION = True  # 设置于上方参数单元
# ```
#
# 配套文件 `extracted_triples.meta.json` 固定记录 Parquet 的内容哈希、模式、行数和
# 抽取器身份。读取时会重新计算哈希；若缓存与记录的数据生成输出不一致，则读取失败。

# %%
EXPECTED_CACHE_COLUMNS = ("subject", "predicate", "object")
CACHE_ROWS_MIN = 100
CACHE_ROWS_MAX = 50_000


def _hash_cache_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# %% [markdown]
# <a id="cache-validator"></a>
#
# ### 缓存校验器
#
# 构建图边前，先校验缓存字节、数据模式和行数。


# %%
def _validate_cache(parquet_path: Path, meta_path: Path) -> pl.DataFrame:
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Cache parquet exists but {meta_path.name} is missing. "
            "Delete the parquet or set RERUN_EXTRACTION=True to regenerate both."
        )
    meta = json.loads(meta_path.read_text())
    current_hash = _hash_cache_bytes(parquet_path)
    if current_hash != meta["content_hash"]:
        raise ValueError(
            f"Cache hash mismatch for {parquet_path.name}: "
            f"file={current_hash[:16]}, meta={meta['content_hash'][:16]}. "
            "Delete both files or set RERUN_EXTRACTION=True."
        )
    df = pl.read_parquet(parquet_path)
    if tuple(df.columns) != EXPECTED_CACHE_COLUMNS:
        raise ValueError(
            f"Cache schema drift: columns={df.columns}, expected={list(EXPECTED_CACHE_COLUMNS)}."
        )
    n_rows = df.height
    if not (CACHE_ROWS_MIN <= n_rows <= CACHE_ROWS_MAX):
        raise ValueError(
            f"Cache row count {n_rows} outside plausible range "
            f"[{CACHE_ROWS_MIN}, {CACHE_ROWS_MAX}]."
        )
    if n_rows != meta["row_count"]:
        raise ValueError(
            f"Cache row count {n_rows} disagrees with meta row_count {meta['row_count']}."
        )
    return df


# %% [markdown]
# <a id="cache-metadata-writer"></a>
#
# ### 缓存元数据写入器
#
# 每当明确启用重新生成时，记录准确的抽取身份信息。


# %%
def _write_cache_meta(parquet_path: Path, meta_path: Path, n_rows: int) -> None:
    meta = {
        "content_hash": _hash_cache_bytes(parquet_path),
        "schema": list(EXPECTED_CACHE_COLUMNS),
        "row_count": n_rows,
        "model_name": MODEL_NAME,
        "max_companies": MAX_COMPANIES,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path.write_text(json.dumps(meta, indent=2))


# %% [markdown]
# <a id="extraction-runner"></a>
#
# ### 抽取运行器
#
# 只有参数明确要求时，才重新生成所有候选三元组。


# %%
def run_full_extraction(filing_records: list[dict]) -> tuple[list[Triple], float]:
    """运行确定性的批量抽取，并显示进度。"""
    started = time.time()
    extracted: list[Triple] = []
    n_batches = (len(filing_records) + BATCH_SIZE - 1) // BATCH_SIZE
    for batch_idx, batch in enumerate(batched(filing_records, BATCH_SIZE)):
        texts = [record["text"][:6000] for record in batch]
        names = [record["company_name"] for record in batch]
        batch_results = extract_relationships_batch(texts, names)
        for triples in batch_results:
            extracted.extend(triples)
        elapsed = time.time() - started
        rate = (batch_idx + 1) / elapsed if elapsed else 0.0
        remaining = (n_batches - batch_idx - 1) / rate if rate else 0.0
        print(
            f"Batch {batch_idx + 1}/{n_batches}: {len(batch)} filings, "
            f"{sum(map(len, batch_results))} relationships, {len(extracted)} total "
            f"[{elapsed:.0f}s elapsed, about {remaining:.0f}s remaining]",
            flush=True,
        )
        torch.cuda.empty_cache()
    return extracted, time.time() - started


# %%
CACHE_DIR = get_chapter_dir(23) / "output" / "supply_chain_cache"
CACHE_PATH = CACHE_DIR / "extracted_triples.parquet"
CACHE_META_PATH = CACHE_DIR / "extracted_triples.meta.json"

if not RERUN_EXTRACTION:
    cached_df = _validate_cache(CACHE_PATH, CACHE_META_PATH)
    CACHE_META = json.loads(CACHE_META_PATH.read_text())
    all_triples = [
        Triple(r["subject"], r["predicate"], r["object"]) for r in cached_df.iter_rows(named=True)
    ]
    extraction_elapsed = None
    # MODEL_NAME 表示重新运行时会使用什么模型，并不代表实际生成缓存的模型；缓存会
    # 记录其自身的数据生成器，覆盖参数也无法追溯改变该信息。
    EXTRACTOR_NAME = CACHE_META["model_name"]
    CACHE_CONTENT_HASH = CACHE_META["content_hash"]
    print(f"Loaded and validated {len(all_triples)} cached triples from {CACHE_PATH.name}")
    print(f"Cache producer: {EXTRACTOR_NAME}, {CACHE_META['row_count']} rows")
    # 缩小到数据生成器记录的公司范围。若缓存生成时设置了 MAX_COMPANIES，则只覆盖
    # 部分语料；下方名单和图表必须描述生成三元组所依据的申报文件。
    CACHE_SCOPE = int(CACHE_META.get("max_companies", 0) or 0)
    if CACHE_SCOPE:
        cached_symbols = sorted(filings_df["symbol"].unique().to_list())[:CACHE_SCOPE]
        filings_df = filings_df.filter(pl.col("symbol").is_in(cached_symbols))
        years = filings_df["year"].unique().sort().to_list()
        print(
            f"Cache covers MAX_COMPANIES={CACHE_SCOPE}: narrowed to {len(filings_df)} "
            f"filings across {filings_df['symbol'].n_unique()} companies"
        )
else:
    all_triples, extraction_elapsed = run_full_extraction(filings_df.to_dicts())
    cache_df = pl.DataFrame([triple.to_dict() for triple in all_triples])
    cache_df.write_parquet(CACHE_PATH)
    _write_cache_meta(CACHE_PATH, CACHE_META_PATH, len(all_triples))
    EXTRACTOR_NAME = MODEL_NAME
    CACHE_CONTENT_HASH = _hash_cache_bytes(CACHE_PATH)
    print(f"Regenerated {len(all_triples)} triples in {extraction_elapsed:.1f}s")

# %% [markdown]
# <a id="7-entity-resolution"></a>
#
# ## 7. 实体解析
#
# 抽取提示将申报方名称提供给模型，并要求其将该名称作为主语返回。缓存中 133 个不同
# 主语字符串里，51 个保持原样。另有 61 个指向相同申报方，但存在大小写、标点或词序
# 差异；21 个则指向其他实体，通常是运营子公司或品牌。若不进行合并，每种拼写都会
# 成为独立节点，下游的每项度数统计都会基于碎片化结果计算。
#
# 本例通过两步解析名称。首先，规范键去除大小写、标点、公司后缀和词序差异，使同一
# 名称的不同写法合并为一个节点。然后，将该键在根据语料构建的 S&P 100 申报方名单中
# 查找；若匹配，则使用申报方的官方名称。第二步使作为他人竞争者出现的公司，与提交
# 自身 10-K 的公司指向同一个节点。

# %% [markdown]
# <a id="canonical-entity-key"></a>
#
# ### 规范实体键
#
# 图中每个名称的连接键。对剩余词项排序后，可将 `SCHWAB CHARLES CORP` 与
# `The Charles Schwab Corporation` 合并；这是此处唯一能够合并词序不同名称的规则。
# 在当前缓存中，该规则恰好合并了一组，即这家公司的四种名称写法。

# %%
CORPORATE_SUFFIXES = frozenset(
    {
        "inc",
        "incorporated",
        "corp",
        "corporation",
        "co",
        "cos",
        "company",
        "companies",
        "plc",
        "ltd",
        "limited",
        "lp",
        "llc",
        "holdings",
        "holding",
        "group",
        "the",
        "nv",
        "sa",
        "ag",
        "new",
        "del",
        "de",
    }
)


def entity_key(name: str) -> str:
    """生成规范连接键：统一大小写、去除标点和公司后缀，并忽略词序。"""
    stripped = re.sub(r"[^a-z0-9]+", " ", name.lower())
    tokens = [token for token in stripped.split() if token not in CORPORATE_SUFFIXES]
    return " ".join(sorted(tokens or stripped.split()))


def normalize_entity_text(name: str) -> str:
    """合并空白，并去除抽取名称末尾的标点。"""
    return " ".join(name.split()).strip(" ,.;:")


# %% [markdown]
# <a id="filer-roster"></a>
#
# ### 申报方名单
#
# 语料包含每家已抽取申报文件公司的官方名称，因此无需猜测三元组中的主语名称。Alphabet
# 以两个股票代码提交文件，但对应同一个公司名称，因此名单以名称为键。

# %%
FILER_ROSTER: dict[str, str] = {}
for filer_name in sorted(set(filings_df["company_name"].to_list())):
    FILER_ROSTER.setdefault(entity_key(filer_name), filer_name)
assert len(FILER_ROSTER) == len(set(filings_df["company_name"].to_list())), (
    "two filers share a canonical key; the roster cannot resolve between them"
)
print(f"Filer roster: {len(FILER_ROSTER)} issuers from {filings_df['symbol'].n_unique()} symbols")

# %% [markdown]
# <a id="entity-alias-map"></a>
#
# ### 实体别名映射
#
# 有些实体不会向 SEC 提交文件，因此申报方名单无法覆盖它们，需要建立简称映射。抽取
# 提示已要求模型输出 `TSMC` 而非完整法定名称；下方打印的命中计数会显示还剩哪些情况
# 需要别名映射处理。

# %%
ENTITY_ALIASES = {
    "Taiwan Semiconductor Manufacturing Company": "TSMC",
    "Taiwan Semiconductor": "TSMC",
    "Foxconn Technology Group": "Foxconn",
    "Hon Hai Precision": "Foxconn",
    "Samsung Electronics": "Samsung",
    "SK Hynix": "SK Hynix",
    "Hynix": "SK Hynix",
    "Advanced Micro Devices": "AMD",
    "Amazon Web Services": "AWS",
    "Microsoft Azure": "Azure",
}
ALIAS_BY_KEY = {entity_key(variant): standard for variant, standard in ENTITY_ALIASES.items()}
assert len(ALIAS_BY_KEY) == len(ENTITY_ALIASES), "two aliases collapse onto one canonical key"

# %% [markdown]
# <a id="generic-entity-filter"></a>
#
# ### 通用实体过滤器
#
# 拒绝无法标识具体公司或组织的类别性短语。筛选器按规范键匹配，而非按原始字符串
# 匹配，因此短语无法通过大小写变化或列表中未定义的连字符形式绕过筛选。

# %%
# 通用类别性短语不是具名图实体。此处使用竖线分隔字符串，以保持面向读者的配置简洁。
GENERIC_ENTITY_NAMES = """
aluminum suppliers|broadcast station group|broadcast station groups|composite suppliers
media corporation|media corporations|numerous suppliers|restaurants|third party suppliers
unaffiliated third party suppliers|consumers|third parties|third party|third-party
third-party manufacturer|third-party manufacturers|third-party tower operators
financial institutions|financial institution|governments|government|government agencies
distributors|wholesale distributors|vendors|wholesalers|travelers|hospitals|merchants
leaf merchants|domestic tobacco growers|fintechs|businesses|pharmaceutical companies
manufacturers|sensor manufacturers|electronics|electronics manufacturing service providers
travel service providers|enterprises|banks|airlines|routers|infrastructure equipment
insurance company clients|academic|energy|healthcare|semiconductor|hd mapping companies
sellers|buyers|startups|suppliers|research and industrial|food & beverage|power & renewables
agricultural|grapes|patients and communities|business and general aviation aircraft operators
mobile providers|other multichannel video providers|digital messaging and payment platforms
high-frequency stores|3000+ small businesses|small, minority- and women-owned businesses
construction, earthmoving, material handling, roadbuilding, and/or forestry equipment locations
""".strip()
GENERIC_ENTITY_KEYS = frozenset(
    entity_key(name.strip()) for name in GENERIC_ENTITY_NAMES.replace("\n", "|").split("|")
)
assert not (GENERIC_ENTITY_KEYS & set(FILER_ROSTER)), "a generic phrase collides with a filer"


# %%
def is_actionable_entity(name: str, predicate: str) -> bool:
    """拒绝无法标识真实图节点的通用占位词。"""
    lower = name.lower()
    if not name or entity_key(name) in GENERIC_ENTITY_KEYS:
        return False
    if predicate == "HAS_SUPPLIER" and "supplier" in lower and lower not in {"supplier.io"}:
        return False
    return not (predicate == "HAS_CUSTOMER" and "customer" in lower)


# %% [markdown]
# <a id="canonical-name-chooser"></a>
#
# ### 规范名称选择器
#
# 共享同一键的所有名称都会合并为一个节点，因此需选取一种表面写法代表这一组。若与
# 申报方匹配，则使用语料中的写法；否则采用最常见的写法。若出现并列，则将全大写
# 写法排在后面，因此一组同时包含 `Apple` 和 `APPLE` 时会规范为 `Apple`。


# %%
def build_canonical_names(triples: list[Triple]) -> tuple[dict[str, str], dict[str, int]]:
    """将每个抽取名称映射到一种规范写法，并统计别名改写次数。"""
    frequency: Counter[str] = Counter()
    forms: dict[str, set[str]] = {}
    for triple in triples:
        for raw in (triple.subject, triple.object):
            name = normalize_entity_text(raw)
            if not name:
                continue
            frequency[name] += 1
            forms.setdefault(entity_key(name), set()).add(name)

    canonical: dict[str, str] = {}
    alias_hits: Counter[str] = Counter()
    for key, group in forms.items():
        if key in FILER_ROSTER:
            chosen = FILER_ROSTER[key]
        elif key in ALIAS_BY_KEY:
            chosen = ALIAS_BY_KEY[key]
            alias_hits[key] += sum(frequency[name] for name in group)
        else:
            chosen = sorted(group, key=lambda name: (-frequency[name], name.isupper(), name))[0]
        for name in group:
            canonical[name] = chosen
    return canonical, alias_hits


def resolve_entity(name: str, canonical: dict[str, str]) -> str:
    """将一个抽取名称解析为规范图节点名称。"""
    cleaned = normalize_entity_text(name)
    return canonical.get(cleaned, cleaned)


# %%
CANONICAL_NAMES, ALIAS_HITS = build_canonical_names(all_triples)

resolved_triples = []
for t in all_triples:
    resolved_subject = resolve_entity(t.subject, CANONICAL_NAMES)
    resolved_object = resolve_entity(t.object, CANONICAL_NAMES)
    if not is_actionable_entity(resolved_subject, t.predicate):
        continue
    if not is_actionable_entity(resolved_object, t.predicate):
        continue
    resolved_triples.append(
        Triple(subject=resolved_subject, predicate=t.predicate, object=resolved_object)
    )

# 去重
unique_triples = list({(t.subject, t.predicate, t.object): t for t in resolved_triples}.values())
print(f"After resolution and dedup: {len(unique_triples)} unique triples")

# %% [markdown]
# <a id="what-resolution-actually-did"></a>
#
# ### 实体解析的实际结果
#
# 打印实际处理结果，而非仅断言处理已经发生。别名表显示哪些条目改写了名称、哪些
# 无法匹配：可能因为该实体已在申报方名单中，也可能因为缓存中不存在相符写法。

# %%
raw_names = {normalize_entity_text(n) for t in all_triples for n in (t.subject, t.object) if n}
merged_names = {CANONICAL_NAMES[n] for n in raw_names if n in CANONICAL_NAMES}
raw_subjects = {normalize_entity_text(t.subject) for t in all_triples}
matched_subjects = {n for n in raw_subjects if entity_key(n) in FILER_ROSTER}
print(f"Distinct extracted names: {len(raw_names)} -> {len(merged_names)} after resolution")
print(
    f"Subject strings matching a filer: {len(matched_subjects)}/{len(raw_subjects)} "
    f"({len(raw_subjects - matched_subjects)} name entities the roster cannot reach)"
)
print("\nAlias map, by rewritten name slots:")
for variant, standard in ENTITY_ALIASES.items():
    key = entity_key(variant)
    if key in FILER_ROSTER:
        reason = f"unused: the filer roster resolves it to {FILER_ROSTER[key]}"
    elif ALIAS_HITS[key]:
        slots = ALIAS_HITS[key]
        reason = f"rewrote {slots} name slot{'s' if slots != 1 else ''}"
    else:
        reason = "unused: no spelling in the cache matches this variant"
    print(f"  {variant} -> {standard}: {reason}")

# %% [markdown]
# <a id="the-names-the-roster-cannot-reach"></a>
#
# ### 名单无法覆盖的名称
#
# 无法匹配任何申报方的主语并非噪声。其中多数是模型输出的运营子公司或品牌名称，而
# 非申报方本身；任何字符串规则都无法将 `KAYAK` 合并为 `Booking Holdings Inc.`。生产
# 流程会通过企业层级关系解析这些名称；本例则将它们保留为独立节点，因此下方公司数
# 大于申报方数量。

# %%
unreachable_subjects = sorted(
    {t.subject for t in unique_triples if entity_key(t.subject) not in FILER_ROSTER}
)
print(f"Subject nodes that are not S&P 100 filers: {len(unreachable_subjects)}")
for name in unreachable_subjects:
    print(f"  {name}")

# %% [markdown]
# <a id="8-graph-statistics"></a>
#
# ## 8. 图统计量
#
# 分析抽取出的知识图谱，以识别集中风险和共同依赖关系。

# %%
# 计算统计量
subjects = set(t.subject for t in unique_triples)
objects = set(t.object for t in unique_triples)
all_entities = subjects | objects
companies = subjects
suppliers = {t.object for t in unique_triples if t.predicate == "HAS_SUPPLIER"}
competitors = {t.object for t in unique_triples if t.predicate == "COMPETES_WITH"}
customers = {t.object for t in unique_triples if t.predicate == "HAS_CUSTOMER"}

filer_companies = {c for c in companies if entity_key(c) in FILER_ROSTER}

supplier_rels = sum(1 for t in unique_triples if t.predicate == "HAS_SUPPLIER")
competitor_rels = sum(1 for t in unique_triples if t.predicate == "COMPETES_WITH")
customer_rels = sum(1 for t in unique_triples if t.predicate == "HAS_CUSTOMER")

# %%
# 查找共同供应商（关键集中风险节点）
supplier_companies = {}
for t in unique_triples:
    if t.predicate == "HAS_SUPPLIER":
        if t.object not in supplier_companies:
            supplier_companies[t.object] = set()
        supplier_companies[t.object].add(t.subject)

shared_suppliers = {s: cs for s, cs in supplier_companies.items() if len(cs) > 1}
assert shared_suppliers, (
    "no supplier is named by more than one company, so the shared-supplier figures "
    "below have nothing to draw. A subsampled extraction run reaches this state."
)

# %%
print("=" * 60)
print("KNOWLEDGE GRAPH STATISTICS")
print("=" * 60)
print(f"Companies analyzed:       {len(companies)}")
print(f"Unique suppliers:         {len(suppliers)}")
print(f"Unique competitors:       {len(competitors)}")
print(f"Unique customers:         {len(customers)}")
print(f"Total entities:           {len(all_entities)}")
print(f"Supplier relationships:   {supplier_rels}")
print(f"Competitor relationships: {competitor_rels}")
print(f"Customer relationships:   {customer_rels}")
print(f"Total relationships:      {len(unique_triples)}")
print(f"  of the companies, S&P 100 filers: {len(filer_companies)}")
print(f"  suppliers named by one company:   {len(suppliers) - len(shared_suppliers)}")
print(f"  suppliers named by more than one: {len(shared_suppliers)}")

if shared_suppliers:
    print("\nSuppliers named by more than one company:")
    sorted_shared = sorted(shared_suppliers.items(), key=lambda x: len(x[1]), reverse=True)
    for supplier, companies_set in sorted_shared[:10]:
        print(f"  {supplier}: {len(companies_set)} companies")

# %% [markdown]
# 几乎所有抽取出的供应商都只被一家公司提及，因此本章所查询的共同结构仅由上方少数
# 供应商构成。这反映的是 10-K 中披露哪些内容，而非供应链的完整情况：申报方会列出
# 必须披露的供应商，只有许多申报方共同依赖的供应商才会重复出现。
#
# 共同供应商度数衡量抽取图中的风险敞口集中程度，不能证明中断概率或因果传播。对抽取
# 出的实体进行审查后，该指标可用于投资组合诊断。

# %% [markdown]
# <a id="relationship-type-distribution"></a>
#
# ### 关系类型分布
#
# 显示边的类别，以及支持“存在共同供应商”这一结论的供应商度数分布。面板 (b) 展示
# 所有被多家公司提及的供应商；其柱状数量本身就是结果，而非按 top-N 截断的结果。

# %%
RELATIONSHIP_FIGURE_ALT = (
    f"Two stacked panels. The upper bar chart counts extracted edges by class: "
    f"{competitor_rels} competitor, {customer_rels} customer and {supplier_rels} "
    f"supplier relationships. The lower horizontal bar chart shows the "
    f"{len(shared_suppliers)} suppliers named by more than one company: "
    + ", ".join(
        f"{name} at {len(cs)}"
        for name, cs in sorted(shared_suppliers.items(), key=lambda kv: -len(kv[1]))
    )
    + " companies."
)

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], constrained_layout=True)

# 面板 (a)：关系数量
rel_types = ["Supplier", "Competitor", "Customer"]
rel_counts = [supplier_rels, competitor_rels, customer_rels]
bars = axes[0].bar(rel_types, rel_counts, color=[COLORS["blue"], COLORS["amber"], COLORS["copper"]])
axes[0].set_ylabel("Number of Relationships")
for bar, count in zip(bars, rel_counts):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 3,
        str(count),
        ha="center",
        fontweight="bold",
    )

# 面板 (b)：展示所有被多家公司提及的供应商，而非 top-N 子集
sorted_shared = sorted(shared_suppliers.items(), key=lambda x: len(x[1]), reverse=True)
names = [s[:20] for s, _ in sorted_shared]
counts = [len(cs) for _, cs in sorted_shared]
axes[1].barh(range(len(names)), counts, color=COLORS["amber"])
axes[1].set_yticks(range(len(names)))
axes[1].set_yticklabels(names, fontsize=8)
axes[1].set_xlabel("Companies naming this supplier")
axes[1].set_title("Suppliers named by more than one company", loc="left")
axes[1].invert_yaxis()
axes[1].text(
    0.99,
    0.05,
    f"{len(suppliers) - len(shared_suppliers)} of {len(suppliers)} extracted suppliers\n"
    "are named by one company only",
    transform=axes[1].transAxes,
    ha="right",
    va="bottom",
    fontsize=8,
    color=COLORS["slate"],
)

add_message_title(
    axes[0],
    "Extracted relationship classes and their shared suppliers",
    subtitle=(
        f"{EXTRACTOR_NAME} extraction from the S&P 100 10-K filings, {min(years)}-{max(years)}"
    ),
)
show_with_alt(fig, RELATIONSHIP_FIGURE_ALT)

# %% [markdown]
# <a id="9-neo4j-batch-loading"></a>
#
# ## 9. 在 Neo4j 中批量加载
#
# 使用 UNWIND 高效批量加载图数据。UNWIND 接收列表参数并将其展开为多行，使单条
# Cypher 语句可在一个事务中创建数百个节点和关系，而无需为每条关系单独执行语句。

# %% [markdown]
# <a id="batch-loader"></a>
#
# ### 批量加载器
#
# 分两轮（先供应商、后竞争者）将所有三元组加载至 Neo4j；使用 MERGE 避免重复，并且
# 只清除本 Notebook 创建的供应链关系。

# %% [markdown]
# <a id="batch-query-runner"></a>
#
# ### 批量查询运行器
#
# 对一批类型相同的三元组执行一条 UNWIND 语句，并返回加载的关系数量。


# %%
def run_unwind_batch(session, batch: list[Triple], query: str) -> int:
    """使用一条 UNWIND 语句批量加载三元组。"""
    batch_data = [triple.to_dict() for triple in batch]
    session.run(query, batch=batch_data)
    return len(batch)


# %% [markdown]
# <a id="unwind-templates-per-predicate"></a>
#
# ### 每种谓语对应的 UNWIND 模板
#
# 每种供应链谓语都有独立的 MERGE 模板。所有模板均按 `:Entity {name}` 合并，并将
# 角色作为第二个标签添加，因为无论名称出现在关系边的哪一侧，它都代表同一个实体。
# 若改为按角色标签合并，此处的 Microsoft 就会成为三个独立节点：申报公司、他人提及的
# 供应商，以及另一家公司提及的客户。


# %%
UNWIND_TEMPLATES: dict[str, str] = {
    "HAS_SUPPLIER": """
        UNWIND $batch AS row
        MERGE (c:Entity {name: row.subject})
        SET c:Company
        MERGE (s:Entity {name: row.object})
        SET s:Supplier
        MERGE (c)-[:HAS_SUPPLIER]->(s)
        """,
    "COMPETES_WITH": """
        UNWIND $batch AS row
        MERGE (c1:Entity {name: row.subject})
        SET c1:Company
        MERGE (c2:Entity {name: row.object})
        SET c2:Company
        MERGE (c1)-[:COMPETES_WITH]->(c2)
        """,
    "HAS_CUSTOMER": """
        UNWIND $batch AS row
        MERGE (c:Entity {name: row.subject})
        SET c:Company
        MERGE (cust:Entity {name: row.object})
        SET cust:Customer
        MERGE (c)-[:HAS_CUSTOMER]->(cust)
        """,
}


# %% [markdown]
# <a id="predicate-scoped-loader"></a>
#
# ### 按谓语范围加载
#
# 对一种谓语的每个三元组批次调用 `run_unwind_batch`。


# %%
def _load_predicate(session, triples: list[Triple], predicate: str, batch_size: int) -> int:
    """使用对应的 UNWIND 模板加载单个谓语下的所有三元组。"""
    subset = [t for t in triples if t.predicate == predicate]
    loaded = 0
    for batch in batched(subset, batch_size):
        loaded += run_unwind_batch(session, batch, UNWIND_TEMPLATES[predicate])
    return loaded


# %% [markdown]
# <a id="clearing-an-existing-graph"></a>
#
# ### 清理已有图
#
# 本 Notebook 与本章其他 Notebook 共用同一个数据库；它是第二个使用 `:Company` 标签
# 的数据写入者：`08_8k_event_extraction` 会将事件关系连接到带有该标签的节点，并将
# `Company.name` 声明为唯一属性。因此，重置时不能删除公司节点，也不能为已有名称遗留
# 第二个节点。
#
# 将已有的 `:Company` 节点纳入 `:Entity` 标签，才能避免重复。若不这么做，当 08 先运行
# 并创建了 `(:Company {name: "Apple Inc."})` 时，`MERGE (:Entity {name: "Apple Inc."})`
# 将无法匹配该节点；加载过程会再创建一个节点，并被唯一性约束拒绝。
#
# 仅删除已无任何关系的实体节点，才能保护 08 创建的内容：若对所有 `:Entity` 执行
# `DETACH DELETE`，也会连同其 `APPOINTED` 和 `ACQUIRED` 边一并删除，因为这些节点
# 纳入实体标签后也带有该标签。


# %%
RESET_STATEMENTS = (
    # 无论由哪个修订版本写入，本 Notebook 自身创建的边。
    "MATCH (:Company)-[r:HAS_SUPPLIER|COMPETES_WITH|HAS_CUSTOMER]->() DELETE r",
    # 全章中每个名称仅对应一个节点：任何基于 :Entity 合并前，先接纳 08 或本 Notebook
    # 早期版本写入的公司节点。
    "MATCH (n:Company) WHERE NOT n:Entity SET n:Entity",
    # 早期版本中按角色标签创建的节点此时已不可访问。
    "MATCH (n:Supplier) WHERE NOT n:Entity DETACH DELETE n",
    "MATCH (n:Customer) WHERE NOT n:Entity DETACH DELETE n",
    # 加载时会重新设置角色标签；若不清理，旧标签节点会在其边被清除后继续存在。
    "MATCH (n:Entity) REMOVE n:Supplier, n:Customer",
    # 完全没有任何边连接的剩余节点不属于任何 Notebook。
    "MATCH (n:Entity) WHERE NOT (n)--() DELETE n",
)


# %% [markdown]
# <a id="top-level-batch-loader"></a>
#
# ### 顶层批量加载器
#
# 重置供应链子图，然后将每种谓语分派给 `_load_predicate` 处理。


# %%
def load_to_neo4j_batch(triples: list[Triple], batch_size: int = 1000) -> int:
    """
    使用 UNWIND 将三元组批量高效地加载到 Neo4j。

    返回已加载的三元组数量。
    """
    if NEO4J_DRIVER is None:
        raise RuntimeError(
            "Neo4j is required for this load step. Start Neo4j and set "
            "NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD."
        )

    loaded = 0
    with NEO4J_DRIVER.session() as session:
        for statement in RESET_STATEMENTS:
            session.run(statement)
        for predicate in UNWIND_TEMPLATES:
            loaded += _load_predicate(session, triples, predicate, batch_size)

    print(f"Loaded {loaded} triples to Neo4j (batch size: {batch_size})")
    return loaded


print("\n" + "=" * 60)
print("NEO4J BATCH LOADING")
print("=" * 60)

load_start_time = time.time()
loaded_count = load_to_neo4j_batch(unique_triples, batch_size=500)
with NEO4J_DRIVER.session() as session:
    persisted_count = session.run(
        "MATCH (:Company)-[r:HAS_SUPPLIER|COMPETES_WITH|HAS_CUSTOMER]->() RETURN count(r) AS n"
    ).single()["n"]
    persisted_entities = session.run(
        "MATCH (n:Entity) WHERE EXISTS { (n)-[:HAS_SUPPLIER|COMPETES_WITH|HAS_CUSTOMER]-() } "
        "RETURN count(n) AS n"
    ).single()["n"]
assert persisted_count == len(unique_triples), (
    f"Neo4j contains {persisted_count} supply-chain edges; expected {len(unique_triples)}"
)
assert persisted_entities == len(all_entities), (
    f"Neo4j holds {persisted_entities} entity nodes on the supply-chain edges; "
    f"expected {len(all_entities)}. A name that reached the graph twice means "
    "resolution did not collapse it."
)
load_elapsed = time.time() - load_start_time
print(f"Loading completed in {load_elapsed:.2f}s")
print(f"Entity nodes on supply-chain edges: {persisted_entities}, edges: {persisted_count}")

# %% [markdown]
# <a id="graph-snapshot"></a>
#
# ### 图快照
#
# `09_knowledge_graph_features` 会读取该图，因此需要确认读取的是
# 快照记录的是本 Notebook 写入的结果，而非部分运行遗留的图。此处根据 Neo4j 返回的
# 图计算并记录身份信息，使下游检查比较两次独立读取结果，而非依赖某人记得更新的常量。
#
# 关系查询语句也出现在 09 中。若任一处发生偏差，两次读取的排序就会不同，哈希比对
# 也会失败；这是预期行为。

# %%
SNAPSHOT_NAME = "ch23_supply_chain"
RELATIONSHIP_QUERY = """
    CALL () {
        MATCH (c:Company)-[:HAS_SUPPLIER]->(s:Supplier)
        RETURN c.name AS company, 'HAS_SUPPLIER' AS predicate, s.name AS related
        UNION ALL
        MATCH (c:Company)-[:COMPETES_WITH]->(peer:Company)
        RETURN c.name AS company, 'COMPETES_WITH' AS predicate, peer.name AS related
        UNION ALL
        MATCH (c:Company)-[:HAS_CUSTOMER]->(cust:Customer)
        RETURN c.name AS company, 'HAS_CUSTOMER' AS predicate, cust.name AS related
    }
    RETURN company, predicate, related
    ORDER BY company, predicate, related
"""


def read_graph_identity(session) -> tuple[str, dict[str, int], int]:
    """按 Neo4j 返回的顺序计算供应链边的哈希，并记录各关系类别的数量。"""
    lines, counts = [], Counter()
    for record in session.run(RELATIONSHIP_QUERY):
        company = " ".join(record["company"].split())
        related = " ".join(record["related"].split())
        lines.append(f"{company}\t{record['predicate']}\t{related}")
        counts[record["predicate"]] += 1
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    return digest, dict(counts), len(lines)


with NEO4J_DRIVER.session() as session:
    graph_sha256, edge_counts, edge_total = read_graph_identity(session)
    SUPPLY_SNAPSHOT = {
        "name": SNAPSHOT_NAME,
        "graph_sha256": graph_sha256,
        "company_count": len(companies),
        "entity_count": persisted_entities,
        "edge_total": edge_total,
        "supplier_edges": edge_counts.get("HAS_SUPPLIER", 0),
        "competitor_edges": edge_counts.get("COMPETES_WITH", 0),
        "customer_edges": edge_counts.get("HAS_CUSTOMER", 0),
        "cache_content_hash": CACHE_CONTENT_HASH,
        "extractor": EXTRACTOR_NAME,
    }
    session.run("MERGE (s:SupplyGraphSnapshot {name: $s.name}) SET s = $s", s=SUPPLY_SNAPSHOT)

assert edge_total == len(unique_triples), (
    f"the snapshot read {edge_total} edges back; the loader wrote {len(unique_triples)}"
)
assert edge_counts == {
    "HAS_SUPPLIER": supplier_rels,
    "COMPETES_WITH": competitor_rels,
    "HAS_CUSTOMER": customer_rels,
}, f"edge classes read back as {edge_counts}"
print(f"Supply graph snapshot {SNAPSHOT_NAME}: sha256 {graph_sha256[:12]}, {edge_total} edges")

# %% [markdown]
# <a id="10-example-queries"></a>
#
# ## 10. 查询示例
#
# 用于供应链分析的 Cypher 查询。

# %%
print("\n" + "=" * 60)
print("EXAMPLE CYPHER QUERIES")
print("=" * 60)

queries = {
    "Find all suppliers for a company": """
MATCH (c:Company {name: 'Apple Inc.'})-[:HAS_SUPPLIER]->(s:Supplier)
RETURN s.name AS Supplier ORDER BY s.name
""",
    "Find shared suppliers across multiple companies": """
MATCH (s:Supplier)<-[:HAS_SUPPLIER]-(c:Company)
WITH s, COLLECT(c.name) AS companies, COUNT(c) AS company_count
WHERE company_count > 1
RETURN s.name AS Supplier, company_count, companies
ORDER BY company_count DESC LIMIT 10
""",
    "Find competitor clusters": """
MATCH (c1:Company)-[:COMPETES_WITH]->(c2:Company)
RETURN c1.name AS Company, COLLECT(c2.name) AS Competitors
ORDER BY SIZE(COLLECT(c2.name)) DESC
""",
    "Supply chain risk - single points of failure": """
MATCH (s:Supplier)<-[:HAS_SUPPLIER]-(c:Company)
WITH s, COUNT(c) AS customer_count
WHERE customer_count >= 3
RETURN s.name AS CriticalSupplier, customer_count
ORDER BY customer_count DESC
""",
}

for name, query in queries.items():
    print(f"\n-- {name} --")
    print(query.strip())

# %% [markdown]
# <a id="11-summary-statistics"></a>
#
# ## 11. 汇总统计量

# %% [markdown]
# 两个阶段的耗时分别记录，不会相加。使用缓存时，当前进程根本没有执行抽取；因此
# “流程总耗时”会将 Neo4j 加载时间误标为生成这些三元组所花费的 27 分钟 GPU 时间。

# %%
summary_stats = {
    "Metric": [
        "Companies analyzed",
        "  of which S&P 100 filers",
        "Entity nodes",
        "Total relationships",
        "Supplier relationships",
        "Competitor relationships",
        "Customer relationships",
        "Unique suppliers",
        "Suppliers named by 2+ companies",
        "Suppliers named by 3+ companies",
        "Extraction time (s)",
        "Neo4j load time (s)",
        "Neo4j edges per second",
    ],
    "Value": [
        str(len(companies)),
        str(len(filer_companies)),
        str(persisted_entities),
        str(len(unique_triples)),
        str(supplier_rels),
        str(competitor_rels),
        str(customer_rels),
        str(len(suppliers)),
        str(len(shared_suppliers)),
        str(len([s for s, cs in shared_suppliers.items() if len(cs) >= 3])),
        "not run (cached)" if extraction_elapsed is None else f"{extraction_elapsed:.1f}",
        f"{load_elapsed:.1f}",
        f"{len(unique_triples) / max(load_elapsed, 1e-6):.0f}",
    ],
}

summary_df = pl.DataFrame(summary_stats)
print("\n" + "=" * 60)
print("FINAL STATISTICS")
print("=" * 60)
print(summary_df)

# %% [markdown]
# <a id="12-network-visualizations"></a>
#
# ## 12. 网络可视化
#
# 提供三种可视化格式：
# 1. **静态图（书籍）**：适合出版的 matplotlib 图。
# 2. **交互图（Notebook）**：使用 pyvis 进行探索。
# 3. **网页导出（D3）**：供网站集成的 JSON 数据。
#
# <a id="trading-applications"></a>
#
# ### 交易应用
#
# 网络视图描述共同供应商和竞争者集群，但不会估计供应中断概率或投资收益；此类结论
# 需要单独证据。

# %%
import networkx as nx

# %% [markdown]
# <a id="build-networkx-graph"></a>
#
# ### 构建 NetworkX 图
#
# 筛选连接数最高的供应商并构建 NetworkX 图进行可视化。这使网络聚焦于供应链中集中
# 风险最高的节点。


# %%
def build_networkx_graph(triples: list[Triple], min_companies: int = 2) -> nx.Graph:
    """构建至少被 `min_companies` 家公司提及的供应商子图。"""
    G = nx.Graph()

    named_by = {}
    for t in triples:
        if t.predicate == "HAS_SUPPLIER":
            named_by.setdefault(t.object, set()).add(t.subject)

    # 此处按数量阈值筛选，而非按排名截取。若排序并保留前 N 个，图中就会出现大量
    # 任意选出的并列项，因为除少数供应商外，其他供应商均只被一家公司提及。
    kept = {s for s, cs in named_by.items() if len(cs) >= min_companies}

    for t in triples:
        if t.predicate == "HAS_SUPPLIER" and t.object in kept:
            G.add_node(t.subject, node_type="company", label=t.subject[:15])
            G.add_node(t.object, node_type="supplier", count=len(named_by[t.object]))
            G.add_edge(t.subject, t.object, edge_type="supplies")

    return G


# %%
# 构建图
MIN_SHARED_COMPANIES = 2
G = build_networkx_graph(unique_triples, min_companies=MIN_SHARED_COMPANIES)
network_suppliers = [n for n, d in G.nodes(data=True) if d.get("node_type") == "supplier"]
network_companies = [n for n, d in G.nodes(data=True) if d.get("node_type") == "company"]
print(f"Network graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
print(
    f"{len(network_suppliers)} suppliers named by {MIN_SHARED_COMPANIES}+ companies, "
    f"reaching {len(network_companies)} of the {len(companies)} companies in the graph"
)
assert len(network_suppliers) == len(shared_suppliers), (
    "the network figure and the shared-supplier count disagree"
)

# %% [markdown]
# <a id="121-static-book-figure"></a>
#
# ### 12.1 书籍静态图
#
# 绘制适合出版的 matplotlib 图，展示供应链集中风险。供应商位于内环（按连接数缩放），
# 公司位于外环，并标注最关键的供应商。

# %%
import math

from matplotlib.lines import Line2D

# 共用 Notebook 样式由 ``utils.style`` 初始化。

# %% [markdown]
# <a id="static-figure-function"></a>
#
# ### 静态图函数
#
# 构建双环布局：供应商放在内环（按度数缩放），公司放在外环。通过标注框标出度数最高
# 的供应商及其依赖公司数量。

# %% [markdown]
# <a id="static-layout-builder"></a>
#
# ### 静态布局构建器
#
# 仅计算一次环形布局，使绘图函数只需处理渲染。


# %%
def build_static_layout(
    G: nx.Graph,
) -> tuple[list[str], list[str], dict[str, tuple[float, float]], list[str]]:
    """区分节点类型，并将其放置在两个同心圆环上。"""
    suppliers = [n for n, d in G.nodes(data=True) if d.get("node_type") == "supplier"]
    companies = [n for n, d in G.nodes(data=True) if d.get("node_type") == "company"]
    pos: dict[str, tuple[float, float]] = {}
    sorted_suppliers = sorted(suppliers, key=lambda x: G.degree(x), reverse=True)
    for i, supplier in enumerate(sorted_suppliers):
        angle = 2 * math.pi * i / len(sorted_suppliers)
        pos[supplier] = (math.cos(angle), math.sin(angle))
    for i, company in enumerate(companies):
        angle = 2 * math.pi * i / len(companies)
        pos[company] = (2.5 * math.cos(angle), 2.5 * math.sin(angle))
    return suppliers, companies, pos, sorted_suppliers


# %% [markdown]
# <a id="static-annotation-helper"></a>
#
# ### 静态标注辅助函数
#
# 将标题、图例和集中度标注框放在同一个辅助函数中，保持主绘图单元简洁。

# %% [markdown]
# <a id="static-supplier-callout"></a>
#
# ### 静态供应商标注框
#
# 突出连接数最高的供应商，使图表能直观地展示集中风险。


# %%
def add_static_supplier_callout(
    ax: plt.Axes, G: nx.Graph, pos: dict[str, tuple[float, float]], sorted_suppliers: list[str]
) -> None:
    """在静态图中标注连接数最高的供应商。"""
    if not sorted_suppliers:
        return
    top = sorted_suppliers[0]
    top_pos = pos[top]
    ax.annotate(
        f"{G.degree(top)} companies\nname this supplier",
        xy=top_pos,
        xytext=(top_pos[0] + 0.8, top_pos[1] + 0.8),
        fontsize=9,
        ha="left",
        arrowprops={"arrowstyle": "->", "color": COLORS["copper"]},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": COLORS["copper"]},
    )


# %% [markdown]
# <a id="static-legend"></a>
#
# ### 静态图例
#
# 将图例句柄存为常量，使图表收尾函数保持简洁。

# %%
STATIC_LEGEND_HANDLES = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=COLORS["blue"],
        markersize=10,
        label="Companies",
    ),
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=COLORS["amber"],
        markersize=14,
        label="Shared suppliers",
    ),
]

# %% [markdown]
# <a id="static-footer"></a>
#
# ### 静态页脚
#
# 单独添加书籍署名，使标注辅助函数保持精简。


# %%
def add_static_footer(ax: plt.Axes) -> None:
    """添加 ML4T 署名页脚。"""
    ax.text(
        0.99,
        0.01,
        "ML4T 3rd Edition",
        transform=ax.transAxes,
        fontsize=8,
        ha="right",
        va="bottom",
        color=COLORS["slate"],
        alpha=0.7,
    )


# %% [markdown]
# <a id="static-annotation-helper-1"></a>
#
# ### 静态标注辅助函数
#
# 网络绘制完成后，添加标注框、标题、图例和页脚。


# %%
def finalize_static_figure(
    ax: plt.Axes,
    G: nx.Graph,
    pos: dict[str, tuple[float, float]],
    sorted_suppliers: list[str],
) -> None:
    """添加供应商标注框、标题、图例和页脚。"""
    add_static_supplier_callout(ax, G, pos, sorted_suppliers)
    add_message_title(
        ax,
        "Suppliers named by several companies, and who names them",
        subtitle=(
            f"{EXTRACTOR_NAME} extraction of S&P 100 10-K excerpts; inner ring sized "
            "by the number of companies naming the supplier"
        ),
    )
    ax.legend(handles=STATIC_LEGEND_HANDLES, loc="upper left", frameon=True)
    add_static_footer(ax)


# %% [markdown]
# <a id="static-figure-function-1"></a>
#
# ### 静态图函数
#
# 使用预先计算的布局渲染网络，再添加标注和图例。


# %%
def create_static_figure(G: nx.Graph) -> plt.Figure:
    """创建适合出版的供应链网络图。"""
    fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
    _, companies, pos, sorted_suppliers = build_static_layout(G)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=COLORS["silver_muted"], width=0.8, alpha=0.6)
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=companies,
        ax=ax,
        node_color=COLORS["blue"],
        node_size=80,
        alpha=0.8,
    )
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=sorted_suppliers,
        ax=ax,
        node_color=COLORS["amber"],
        node_size=[100 + G.degree(n) * 20 for n in sorted_suppliers],
        alpha=0.9,
    )
    top_supplier_labels = {n: n for n in sorted_suppliers[:6]}
    nx.draw_networkx_labels(
        G, pos, labels=top_supplier_labels, ax=ax, font_size=7, font_weight="bold"
    )
    finalize_static_figure(ax, G, pos, sorted_suppliers)
    ax.axis("off")
    return fig


# %%
# 在 Notebook 中内嵌显示静态图。适合出版的 PNG/PDF
# (`figure_23_3_supply_chain_network.*`) 由书籍仓库的图表脚本生成，不在此处保存。Notebook
# 只显示图表，不写出出版文件。
OUTPUT_ROOT = Path(os.getenv("ML4T_OUTPUT_DIR", get_chapter_dir(23) / "output"))
VIZ_DIR = OUTPUT_ROOT / "ch23" / "supply_chain_visualizations"
VIZ_DIR.mkdir(parents=True, exist_ok=True)

static_fig = create_static_figure(G)
top_shared_name, top_shared_companies = max(shared_suppliers.items(), key=lambda kv: len(kv[1]))
show_with_alt(
    static_fig,
    f"A two-ring network diagram. The inner ring holds the {len(network_suppliers)} "
    f"suppliers named by more than one company, the largest being {top_shared_name} at "
    f"{len(top_shared_companies)} companies. The outer ring holds the "
    f"{len(network_companies)} companies that name at least one of them, each joined "
    "by a line to the suppliers it names.",
)

# %% [markdown]
# 在抽取候选图中，内环节点越大，表示提及该供应商的公司越多。这种共同邻居结构可在
# 图表示中直接查询。由于图中省略了所有只被一家机构提及的供应商（它们几乎占全部
# 供应商），所以展示的是图中的共同结构，而非图中大多数内容。若要构建中断情景，还
# 需事件证据，以及将风险敞口与投资组合结果联系起来的模型。

# %% [markdown]
# <a id="122-interactive-notebook-visualization"></a>
#
# ### 12.2 Notebook 交互式可视化
#
# 使用 pyvis 网络图进行交互式探索（悬停、缩放、拖动）。悬停时节点会显示供应商风险
# 等级（根据依赖公司数量分为 HIGH/MEDIUM/LOW）。

# %%
from pyvis.network import Network

# %% [markdown]
# <a id="interactive-graph-builder"></a>
#
# ### 交互式图构建器
#
# 创建 pyvis 力导向图，并为每个节点添加工具提示，展示集中风险等级和供应商详情。

# %% [markdown]
# <a id="interactive-node-labels"></a>
#
# ### 交互式节点标签
#
# 使用共用的风险分类器，使供应商工具提示和 D3 导出应用相同的高、中、低阈值。


# %% [markdown]
# 根据提及供应商的公司数量设定阈值。它们是用于显示的截断点，而非校准后的风险尺度：
# 此处不估计中断概率，所用数量仅反映申报文件实际提及的内容。

# %%
RISK_HIGH_COMPANIES = 10
RISK_MEDIUM_COMPANIES = 5


def supplier_risk_level(count: int) -> str:
    """根据提及某供应商的公司数量对其分档，以供 Notebook 显示。"""
    if count >= RISK_HIGH_COMPANIES:
        return "HIGH"
    if count >= RISK_MEDIUM_COMPANIES:
        return "MEDIUM"
    return "LOW"


# %% [markdown]
# <a id="interactive-graph-builder-1"></a>
#
# ### 交互式图构建器
#
# 创建 pyvis 网络图，添加供应商风险工具提示和紧凑的公司标签，供 Notebook 中探索。

# %% [markdown]
# <a id="interactive-node-helper"></a>
#
# ### 交互式节点辅助函数
#
# 逐个添加节点，使 pyvis 主构建器只负责调度。


# %%
def add_interactive_node(net: Network, G: nx.Graph, node: str, data: dict[str, object]) -> None:
    """添加带工具提示的供应商或公司节点。"""
    if data.get("node_type") == "supplier":
        count = G.degree(node)
        title = (
            f"<b>{node}</b><br>Supplies {count} companies"
            f"<br><i>Concentration risk: {supplier_risk_level(count)}</i>"
        )
        net.add_node(node, label=node, color=COLORS["amber"], size=15 + count * 3, title=title)
        return
    neighbors = list(G.neighbors(node))
    supplier_list = ", ".join(neighbors[:5])
    title = f"<b>{node}</b><br>Key suppliers: {supplier_list}"
    net.add_node(node, label=node[:12], color=COLORS["blue"], size=20, title=title)


# %% [markdown]
# <a id="interactive-edge-helper"></a>
#
# ### 交互式边辅助函数
#
# 单独构建 pyvis 的边层，使图构建单元保持简短。


# %%
def add_interactive_edges(net: Network, G: nx.Graph) -> None:
    """向 pyvis 图添加供应关系边。"""
    for u, v in G.edges():
        net.add_edge(u, v, color=COLORS["silver_muted"])


# %% [markdown]
# <a id="interactive-graph-builder-2"></a>
#
# ### 交互式图构建器
#
# 使用节点和边辅助函数组装 pyvis 网络；若收到请求，再保存 HTML 数据文件。


# %%
def create_interactive_graph(G: nx.Graph, output_path: Path | None = None) -> str | None:
    """创建 pyvis 交互式可视化。"""
# 在临时目录中构建网络，避免 pyvis 在仓库根目录生成 lib/ 文件夹（某些版本会忽略
# cdn_resources 设置）。
    orig_cwd = os.getcwd()
    tmp_dir = tempfile.mkdtemp(prefix="pyvis_")
    try:
        os.chdir(tmp_dir)
        net = Network(
            height="600px",
            width="100%",
            bgcolor="#FAFAF9",
            font_color=COLORS["blue"],
            cdn_resources="remote",  # 使用 CDN，而非将 lib/ 打包到当前工作目录
        )
        net.force_atlas_2based()

        for node, data in G.nodes(data=True):
            add_interactive_node(net, G, node, data)
        add_interactive_edges(net, G)

        if output_path:
            html_path = output_path.with_suffix(".html")
            net.save_graph(str(html_path))
            print(f"Saved interactive graph to {html_path.name}")
            return str(html_path)
    finally:
        os.chdir(orig_cwd)

    return None


interactive_path = create_interactive_graph(G, VIZ_DIR / "supply_chain_interactive")

# %% [markdown]
# <a id="123-d3js-web-export"></a>
#
# ### 12.3 D3.js 网页导出
#
# 将图数据导出为 JSON，供书籍网站上的 D3.js 力导向图可视化集成使用。

# %% [markdown]
# <a id="d3-json-exporter"></a>
#
# ### D3 JSON 导出器
#
# 将 NetworkX 图转换为 D3.js 力模拟所需的 `{nodes, links, metadata}` 格式，并为每个
# 节点附上风险等级标注。

# %% [markdown]
# <a id="d3-node-export"></a>
#
# ### D3 节点导出
#
# 构建节点表，并为 D3 力布局分配稳定的整数索引。


# %%
def build_d3_nodes(G: nx.Graph) -> tuple[list[dict[str, object]], dict[str, int]]:
    """创建 D3 节点，并生成稳定的节点索引映射。"""
    nodes = []
    node_index = {}
    for i, (node, data) in enumerate(G.nodes(data=True)):
        node_index[node] = i
        node_type = data.get("node_type", "unknown")
        degree = G.degree(node)
        nodes.append(
            {
                "id": node,
                "group": 1 if node_type == "supplier" else 2,
                "type": node_type,
                "degree": degree,
                # 公司的度数表示其提及的供应商数量，不对应供应商等级阈值。因此，仅为
                # 供应商设置等级。
                "risk_level": (
                    supplier_risk_level(degree).lower() if node_type == "supplier" else None
                ),
            }
        )
    return nodes, node_index


# %% [markdown]
# <a id="d3-link-export"></a>
#
# ### D3 关系边导出
#
# 将 NetworkX 边转换为网站可视化使用的 `{source, target, type}` 记录。


# %%
def build_d3_links(G: nx.Graph, node_index: dict[str, int]) -> list[dict[str, object]]:
    """将 NetworkX 边转换为 D3 关系边。"""
    links = []
    for u, v, data in G.edges(data=True):
        if u in node_index and v in node_index:
            links.append(
                {
                    "source": node_index[u],
                    "target": node_index[v],
                    "type": data.get("edge_type", "supplies"),
                }
            )
    return links


# %% [markdown]
# <a id="d3-metadata-export"></a>
#
# ### D3 元数据导出
#
# 汇总图数据，使网站能够展示数量和集中度统计。


# %%
def build_d3_metadata(
    nodes: list[dict[str, object]], links: list[dict[str, object]]
) -> dict[str, object]:
    """为 D3 导出生成元数据。"""
    return {
        "total_companies": len([n for n in nodes if n["type"] == "company"]),
        "total_suppliers": len([n for n in nodes if n["type"] == "supplier"]),
        "total_relationships": len(links),
        "high_risk_threshold": RISK_HIGH_COMPANIES,
        "high_risk_suppliers": len(
            [n for n in nodes if n["type"] == "supplier" and n["risk_level"] == "high"]
        ),
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


# %% [markdown]
# <a id="d3-json-exporter-1"></a>
#
# ### D3 JSON 导出器
#
# 合并节点、关系边和元数据构建器，生成网站力导向可视化使用的 JSON 数据文件。


# %%
def export_d3_json(G: nx.Graph, output_path: Path) -> dict:
    """导出 D3.js 可视化所需的图数据。"""
    nodes, node_index = build_d3_nodes(G)
    links = build_d3_links(G, node_index)
    d3_data = {"nodes": nodes, "links": links, "metadata": build_d3_metadata(nodes, links)}
    with open(output_path, "w") as f:
        json.dump(d3_data, f, indent=2)
    print(f"Saved D3 JSON to {output_path.name}")

    return d3_data


d3_data = export_d3_json(G, VIZ_DIR / "supply_chain_d3.json")
print(f"D3 export: {d3_data['metadata']}")

# %% [markdown]
# <a id="124-d3js-html-template"></a>
#
# ### 12.4 D3.js HTML 模板
#
# 用于书籍网站的独立 HTML 文件，内嵌 D3 可视化。模板包含 CSS 样式、力导向布局、
# 拖拽交互以及按风险等级着色的悬停工具提示。图数据以行内 JSON 注入。

# %%
D3_HTML_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Supply Chain Knowledge Graph - ML4T</title>
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <style>
        body {
            font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            margin: 0;
            padding: 20px;
            background: #FAFAF9;
        }
        h1 {
            color: #0a1628;
            text-align: center;
            margin-bottom: 10px;
        }
        .subtitle {
            color: #1a2d4a;
            text-align: center;
            margin-bottom: 20px;
        }
"""

# %%
D3_HTML_HEAD += """
        #graph {
            width: 100%;
            height: 600px;
            border: 1px solid #e8e8e6;
            border-radius: 8px;
            background: white;
        }
        .tooltip {
            position: absolute;
            background: white;
            border: 1px solid #D4A84B;
            border-radius: 4px;
            padding: 10px;
            font-size: 12px;
            pointer-events: none;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
"""

# %%
D3_HTML_HEAD += """
        .legend {
            display: flex;
            justify-content: center;
            gap: 30px;
            margin-top: 15px;
        }
        .legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .legend-circle {
            width: 16px;
            height: 16px;
            border-radius: 50%;
        }
        .stats {
            text-align: center;
            color: #1a2d4a;
            margin-top: 15px;
            font-size: 14px;
        }
    </style>
</head>
"""

# %%
D3_HTML_BODY = """
<body>
    <h1>Supply Chain Concentration Risk</h1>
    <p class="subtitle">Interactive Knowledge Graph from SEC 10-K Filings</p>
    <div id="graph"></div>
    <div class="legend">
        <div class="legend-item">
            <div class="legend-circle" style="background: #D4A84B;"></div>
            <span>Shared suppliers (node size = companies naming them)</span>
        </div>
        <div class="legend-item">
            <div class="legend-circle" style="background: #0a1628;"></div>
            <span>Companies</span>
        </div>
    </div>
    <div class="stats" id="stats"></div>
"""

# %%
D3_HTML_SETUP = """
    <script>
    const graphData = GRAPH_DATA_PLACEHOLDER;

    const width = document.getElementById('graph').clientWidth;
    const height = 600;

    const svg = d3.select('#graph')
        .append('svg')
        .attr('width', width)
        .attr('height', height);

    // Color scale
    const color = d3.scaleOrdinal()
        .domain([1, 2])
        .range(['#D4A84B', '#0a1628']);

    // Tooltip
    const tooltip = d3.select('body').append('div')
        .attr('class', 'tooltip')
        .style('opacity', 0);
"""

# %%
D3_HTML_FORCES = """
    // Force simulation
    const simulation = d3.forceSimulation(graphData.nodes)
        .force('link', d3.forceLink(graphData.links).id((d, i) => i).distance(80))
        .force('charge', d3.forceManyBody().strength(-200))
        .force('center', d3.forceCenter(width / 2, height / 2))
        .force('collision', d3.forceCollide().radius(d => d.group === 1 ? 10 + d.degree * 2 : 15));

    // Links
    const link = svg.append('g')
        .selectAll('line')
        .data(graphData.links)
        .join('line')
        .attr('stroke', '#e8e8e6')
        .attr('stroke-width', 1.5);
"""

# %%
D3_HTML_NODES = """
    // Nodes
    const node = svg.append('g')
        .selectAll('circle')
        .data(graphData.nodes)
        .join('circle')
        .attr('r', d => d.group === 1 ? 8 + d.degree * 2 : 10)
        .attr('fill', d => color(d.group))
        .attr('stroke', '#fff')
        .attr('stroke-width', 1.5)
        .call(drag(simulation))
        .on('mouseover', (event, d) => {
            tooltip.transition().duration(200).style('opacity', .9);
            const riskColor = d.risk_level === 'high' ? '#ef4444' : d.risk_level === 'medium' ? '#D4A84B' : '#10b981';
            tooltip.html(`<strong>${d.id}</strong><br/>
                Type: ${d.type}<br/>
                Connections: ${d.degree}<br/>
                ${d.type === 'supplier' ? `<span style="color:${riskColor}">Risk: ${d.risk_level.toUpperCase()}</span>` : ''}`)
                .style('left', (event.pageX + 10) + 'px')
                .style('top', (event.pageY - 10) + 'px');
        })
        .on('mouseout', () => {
            tooltip.transition().duration(500).style('opacity', 0);
        });
"""

# %%
D3_HTML_LABELS = """
    // Labels for high-degree suppliers
    const labels = svg.append('g')
        .selectAll('text')
        .data(graphData.nodes.filter(d => d.group === 1 && d.degree >= 5))
        .join('text')
        .text(d => d.id)
        .attr('font-size', 10)
        .attr('dx', 12)
        .attr('dy', 4)
        .attr('fill', '#1a2d4a');
"""

# %%
D3_HTML_DRAG = """
    simulation.on('tick', () => {
        link
            .attr('x1', d => d.source.x)
            .attr('y1', d => d.source.y)
            .attr('x2', d => d.target.x)
            .attr('y2', d => d.target.y);

        node
            .attr('cx', d => d.x = Math.max(20, Math.min(width - 20, d.x)))
            .attr('cy', d => d.y = Math.max(20, Math.min(height - 20, d.y)));

        labels
            .attr('x', d => d.x)
            .attr('y', d => d.y);
    });

    function drag(simulation) {
        return d3.drag()
            .on('start', (event, d) => {
                if (!event.active) simulation.alphaTarget(0.3).restart();
                d.fx = d.x;
                d.fy = d.y;
            })
            .on('drag', (event, d) => {
                d.fx = event.x;
                d.fy = event.y;
            })
            .on('end', (event, d) => {
                if (!event.active) simulation.alphaTarget(0);
                d.fx = null;
                d.fy = null;
            });
    }
"""

# %%
D3_HTML_FOOT = """
    // Stats
    document.getElementById('stats').innerHTML =
        `${graphData.metadata.total_companies} companies | ` +
        `${graphData.metadata.total_suppliers} shared suppliers | ` +
        `${graphData.metadata.total_relationships} supply relationships | ` +
        `<strong>${graphData.metadata.high_risk_suppliers} named by ${graphData.metadata.high_risk_threshold}+ companies</strong>`;
    </script>
</body>
</html>
"""

# %%
D3_HTML_TEMPLATE = "".join(
    [
        D3_HTML_HEAD,
        D3_HTML_BODY,
        D3_HTML_SETUP,
        D3_HTML_FORCES,
        D3_HTML_NODES,
        D3_HTML_LABELS,
        D3_HTML_DRAG,
        D3_HTML_FOOT,
    ]
)

# %%
# 创建内嵌数据的独立 HTML 文件
html_with_data = D3_HTML_TEMPLATE.replace("GRAPH_DATA_PLACEHOLDER", json.dumps(d3_data))
d3_html_path = VIZ_DIR / "supply_chain_d3.html"
with open(d3_html_path, "w") as f:
    f.write(html_with_data)
print(f"Saved D3 HTML visualization to {d3_html_path.name}")

# %% [markdown]
# <a id="13-execution-summary"></a>
#
# ## 13. 执行摘要

# %%
print("\n" + "=" * 60)
print("NOTEBOOK EXECUTION COMPLETE")
print("=" * 60)
print(f"Triple source: {'cache' if not RERUN_EXTRACTION else 'live extraction'}")
print(f"Extractor: {EXTRACTOR_NAME}")
print(f"Companies: {len(companies)} ({len(filer_companies)} S&P 100 filers)")
print(f"Total relationships: {len(unique_triples)}")
print(f"Most widely named supplier: {top_shared_name} ({len(top_shared_companies)} companies)")
print("\nVisualizations:")
print("  - Static: displayed inline (publication PNG/PDF generated book-side)")
print("  - Interactive: supply_chain_interactive.html")
print("  - D3 web: supply_chain_d3.html")
print("\nReady for Graph RAG integration (03_graph_rag_qa.py)")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **使用 LLM 构建知识图谱**：7B 参数模型从准备好的 10-K 语料中生成候选供应商、
#    客户和竞争者三元组。缓存经过来源校验，但本例未验证边的精确度。
#
# 2. **实体解析应基于语料，而非查找表**：上方打印的别名表几乎没有改写内容，因为抽取
#    提示已要求使用简称。真正起作用的是规范键和语料中的申报方名单；这也是唯一能将
#    被描述为竞争者的公司合并到其 10-K 申报公司节点上的方法。两种方法都基于字符串
#    规则；如果出现的是子公司而非申报方，则都会失败。
#
# 3. **批量加载将图写入与信息抽取分开**：UNWIND 按关系类型分批发送数据。本次执行
#    分别报告两个阶段的运行情况，不把单个图规模当作扩展能力基准。
#
# 4. **共享结构很稀疏，计数本身就是结论**：几乎所有抽取到的供应商都只被一家
#    公司提及。若将供应商排序并保留前十二名，就会掩盖这一点，因为第十二名只是
#    大量并列于一家公司的任意成员。按提及数量设置截断值，则可让图表反映实际存在的
#    共享结构规模。
#
# 5. **一个名称对应一个节点**：若按角色标签而非实体合并，同时作为供应商和客户出现的
#    公司会被拆成三个同名节点，所有基于这些节点计算的度数都会出错。加载时会断言
#    Neo4j 返回的节点数等于已解析名称的去重数量。
#
# 6. **图结构支持关系诊断**：关系被显式表达后，即可直接计算共同供应商度数。若只有
#    检索索引，要回答相同的汇总问题，还需另建关系层。
#
# **下一步**：参阅 `03_graph_rag_qa`，了解如何使用自然语言查询知识图谱（Graph RAG
# 和 text-to-Cypher）；参阅 `09_knowledge_graph_features`，了解如何将图拓扑转换为
# 表格机器学习特征。

# %%
completion_record = {
    "source_filings": filings_df.height,
    "year_min": min(years),
    "year_max": max(years),
    "extractor": EXTRACTOR_NAME,
    "raw_triples": len(all_triples),
    "distinct_raw_names": len(raw_names),
    "candidate_edges": len(unique_triples),
    "supplier_edges": supplier_rels,
    "competitor_edges": competitor_rels,
    "customer_edges": customer_rels,
    "subject_companies": len(companies),
    "filer_companies": len(filer_companies),
    "entity_nodes": persisted_entities,
    "persisted_edges": persisted_count,
    "shared_suppliers": len(shared_suppliers),
    "top_supplier": top_shared_name,
    "top_supplier_degree": len(top_shared_companies),
    "graph_sha256": graph_sha256,
    "llm_loaded": LLM_MODEL is not None,
}
print("COMPLETION_RECORD=" + json.dumps(completion_record, sort_keys=True))
