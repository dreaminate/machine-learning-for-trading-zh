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
# # Entity Resolution：把公司名称映射到证券标识
#
# **第 4 章：基本面与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：§4.2 实体解析
#
# ## 目的
#
# 实体解析是多源数据整合的关键问题。合并任何数据前，都必须把 `IBM Corp` 和
# `International Business Machines` 等现实中的不同名称正确连接到同一个唯一证券标识符。
# 本 Notebook 演示从确定性方法到基于 ML 的分层匹配方法。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 理解实体解析问题及其重要性
# - 构建分层匹配方法：deterministic -> probabilistic -> ML-based
# - 使用标准标识符（LEI、CIK、FIGI、CUSIP、ISIN）
# - 对不一致名称应用 fuzzy string matching
# - 评估匹配质量并处理边缘情况
#
# ## 交叉参考
#
# - **上游**：另类数据供应商、政府合同、网页抓取数据
# - **下游**：第 8 章 `fundamental_factors.py`，以及任何多源分析
# - **相关内容**：`02_sec_filing_explorer.py`（CIK 映射）
#
# ## 核心概念
#
# - **Deterministic Matching**：使用强标识符（LEI、CIK、FIGI）精确匹配
# - **Probabilistic Matching**：fuzzy string 算法（Levenshtein、Jaro-Winkler）
# - **ML-Based Matching**：embedding 可以找回改写和缩写；更名与子公司仍需要人工维护的 alias table
# - **Master Security Database**：连接所有标识符的中央存储库

# %%
"""用确定性标识、fuzzy string 与可选 embedding 演示 entity resolution。"""

import os
import warnings

warnings.filterwarnings("ignore")


import numpy as np
import plotly.express as px
import polars as pl
from rapidfuzz import fuzz as rfuzz
from rapidfuzz import process as rprocess

# %% tags=["parameters"]
# 本 Notebook 无可调生产参数；保留 parameters cell 供 CI 使用。

# %% [markdown]
# ## 1. Entity Resolution 问题
#
# ### 常见歧义
#
# 以下例子说明大小写清洗和名称相似度为什么不够：
#
# | Source A | Source B | 关系 |
# |----------|----------|------|
# | "Apple Inc." | "APPLE INC" | 同一名称变体 |
# | "Microsoft Corporation" | "MSFT" | 公司名称与 ticker |
# | "ZOOM Video Communications" | "Zoom Technologies Inc" | 不同公司 |
# | "Alphabet Inc." | "Google LLC" | parent 与 subsidiary |
# | "Meta Platforms Inc." | "Facebook Inc." | 更名历史 |
#
# 错误 match 会把事件、基本面或价格接到错误证券上，且通常不会触发显式异常。

# %%
# 构造同一公司的多种原始写法。
messy_company_names = pl.DataFrame(
    {
        "source": ["SEC Filing", "News Feed", "Alt Data", "Price Feed", "Research"],
        "company_name": [
            "MICROSOFT CORPORATION",
            "Microsoft Corp.",
            "microsoft corp",
            "MSFT",
            "Microsoft (NASDAQ: MSFT)",
        ],
        "ticker_if_available": [None, None, None, "MSFT", "MSFT"],
    }
)

messy_company_names

# %% [markdown]
# ## 2. 标准标识：第一道防线
#
# 标准标识可用时，可以进行确定性匹配：
#
# | 标识 | 说明 | 覆盖范围 | 示例 |
# |------|------|----------|------|
# | **CIK** | SEC Central Index Key | 美国 SEC 申报人 | 0000789019（MSFT） |
# | **LEI** | Legal Entity Identifier | 全球 250 万以上实体 | INR2EJN1ERAN0W5ZP974（MSFT） |
# | **FIGI** | Financial Instrument Global Identifier | 全球证券 | BBG000BPH459（MSFT） |
# | **CUSIP** | 美国/加拿大证券标识 | 美国/加拿大 | 594918104（MSFT） |
# | **ISIN** | 国际证券标识 | 全球 | US5949181045（MSFT） |
# | **Ticker** | 交易所代码 | 特定交易所 | MSFT |

# %%
# 构造小型 reference table。
COMPANY_NAMES = [
    "Microsoft Corporation",
    "Apple Inc.",
    "Alphabet Inc.",
    "Amazon.com Inc.",
    "Meta Platforms Inc.",
    "NVIDIA Corporation",
    "Tesla Inc.",
    "Berkshire Hathaway Inc.",
    "JPMorgan Chase & Co.",
    "Johnson & Johnson",
]
TICKERS = ["MSFT", "AAPL", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "BRK.B", "JPM", "JNJ"]
CIKS = [
    "0000789019",
    "0000320193",
    "0001652044",
    "0001018724",
    "0001326801",
    "0001045810",
    "0001318605",
    "0001067983",
    "0000019617",
    "0000200406",
]
EXCHANGES = ["NASDAQ"] * 7 + ["NYSE"] * 3

# %%
reference_securities = pl.DataFrame(
    {
        "company_name": COMPANY_NAMES,
        "ticker": TICKERS,
        "cik": CIKS,
        "exchange": EXCHANGES,
    }
)
reference_securities

# %% [markdown]
# ## 3. 第一层：Deterministic Matching
#
# 对 source 与 reference 均存在的强标识做精确 join。


# %%
def deterministic_match(
    source_df: pl.DataFrame, reference_df: pl.DataFrame, match_columns: list[str]
) -> pl.DataFrame:
    """按标识精确值依次填充未匹配记录。"""
    result = source_df.clone()
    result = result.with_columns(pl.lit(None).alias("matched_ticker"))
    result = result.with_columns(pl.lit(None).alias("match_method"))

    for col in match_columns:
        if col not in source_df.columns or col not in reference_df.columns:
            continue

        # 只处理此前尚未匹配的记录。
        unmatched_mask = result["matched_ticker"].is_null()

        if unmatched_mask.sum() == 0:
            break

        # Reference key 去重，避免 duplicate key 导致行数膨胀。
        ref_dedup = reference_df.select([col, "ticker"]).unique(subset=[col], keep="first")
        matches = source_df.join(ref_dedup, on=col, how="left")

        # 写入当前标识列命中的 ticker 与方法。
        result = result.with_columns(
            [
                pl.when(unmatched_mask & matches["ticker"].is_not_null())
                .then(matches["ticker"])
                .otherwise(result["matched_ticker"])
                .alias("matched_ticker"),
                pl.when(unmatched_mask & matches["ticker"].is_not_null())
                .then(pl.lit(f"deterministic:{col}"))
                .otherwise(result["match_method"])
                .alias("match_method"),
            ]
        )

    return result


# 示例：按 CIK 匹配。
source_with_cik = pl.DataFrame(
    {
        "filing_id": [1, 2, 3],
        "company_name": ["MSFT INC", "APPLE COMPUTER", "UNKNOWN CORP"],
        "cik": ["0000789019", "0000320193", "9999999999"],
    }
)

matched = deterministic_match(
    source_with_cik, reference_securities, match_columns=["cik", "ticker"]
)
matched

# %% [markdown]
# ## 4. 第二层：Fuzzy String Matching
#
# 缺少强标识时，可比较名称表面形式：
#
# - **Levenshtein distance**：插入、删除和替换的编辑距离；
# - **Jaro–Winkler**：提高共同前缀权重；
# - **Token set ratio**：弱化词序和重复 token；
# - **Partial ratio**：比较最佳子串。


# %%
def normalize_company_name(name: str) -> str:
    """
    规范化公司名称以便匹配。

    移除常见后缀和标点，并统一大小写。
    """
    if not name:
        return ""

    name = name.upper().strip()

    # 移除常见公司后缀。
    suffixes = [
        " INC.",
        " INC",
        " INCORPORATED",
        " CORP.",
        " CORP",
        " CORPORATION",
        " LLC",
        " LLP",
        " LP",
        " LTD",
        " LIMITED",
        " CO.",
        " CO",
        " COMPANY",
        " PLC",
        " SA",
        " AG",
        " NV",
        " SE",
        " GROUP",
        " HOLDINGS",
    ]
    for suffix in suffixes:
        if name.endswith(suffix):
            name = name[: -len(suffix)]

    # 统一部分标点。
    name = name.replace(",", "").replace(".", "").replace("&", "AND")

    # 压缩空白。
    name = " ".join(name.split())

    return name


# %%
def prepare_candidates(candidates: list[str]) -> tuple[list[str], list[str]]:
    """
    预先规范化候选名称。

    批处理前调用一次，减少每个 query 重复清洗同一候选集的成本；最近邻扫描本身仍为
    $O(NM)$。

    返回
    -------
    tuple[list[str], list[str]]
        ``(normalized_candidates, original_candidates)``。
    """
    return [normalize_company_name(c) for c in candidates], candidates


# %% [markdown]
# ### 单条 Fuzzy Match
# 根据候选列表，为一个公司名称找出最佳模糊匹配。


# %%
def fuzzy_match_company(
    query: str,
    candidates: list[str],
    threshold: int = 80,
    method: str = "token_set_ratio",
    candidates_norm: list[str] | None = None,
) -> tuple[str | None, int]:
    """返回 fuzzy score 最高且超过阈值的候选，否则返回 ``(None, 0)``。"""
    query_norm = normalize_company_name(query)

    # 批处理优先复用预先规范化的候选。
    if candidates_norm is None:
        candidates_norm = [normalize_company_name(c) for c in candidates]

    # 建立 normalized name 到首个原候选位置的索引。
    norm_to_first_idx: dict[str, int] = {}
    for i, n in enumerate(candidates_norm):
        if n not in norm_to_first_idx:
            norm_to_first_idx[n] = i

    scorer = {
        "ratio": rfuzz.ratio,
        "partial_ratio": rfuzz.partial_ratio,
        "token_sort_ratio": rfuzz.token_sort_ratio,
        "token_set_ratio": rfuzz.token_set_ratio,
    }.get(method, rfuzz.token_set_ratio)

    result = rprocess.extractOne(query_norm, candidates_norm, scorer=scorer, score_cutoff=threshold)

    if result:
        idx = norm_to_first_idx[result[0]]
        return candidates[idx], int(result[1])

    return None, 0


# 检查若干名称变体。
test_names = [
    "MICROSOFT CORP",
    "Microsoft Corporation Inc",
    "msft",
    "Apple Computer",
    "ALPHABET INC CLASS A",
    "Google LLC",  # 子公司，匹配难度更高。
    "Amazon Web Services",  # 子公司
    "Facebook Inc",  # 旧名称
    "NVIDIA CORP",
    "Tesla Motors",  # 旧名称
]

reference_names = reference_securities["company_name"].to_list()

print("Fuzzy Matching Results:")
for name in test_names:
    match, score = fuzzy_match_company(name, reference_names, threshold=70)
    status = "[OK]  " if match else "[FAIL]"
    print(f"{status} {name!r:42}  -> {str(match)!r:28}  (score: {score})")

# %% [markdown]
# ## 5. 第三层：使用 Embedding 的 ML 匹配
#
# Fuzzy score 比较的是*表面形式*，会奖励共享 token 与字符，因此仍存在两个缺口。作为名称
# 使用的 ticker（如 `msft`）与 `Microsoft Corporation` 没有共同字符；
# `Amazon Web Services` 这样的改写在去除后缀后也与 `Amazon.com` 没有共同 token，二者都会被 fuzzy
# matching 完全漏掉。Sentence embedding 模型将每个名称映射为向量，向量近邻具有*语义*
# 关联，因此 cosine similarity 可以找回含义相近、但拼写不同的匹配。
#
# 这里使用 `all-MiniLM-L6-v2` 生成 embedding。该小型模型在这组数据上本地运行耗时不到
# 一秒，再把每个查询名称匹配到最近的参考名称。模型从本地 Hugging Face cache 加载；
# `HF_HUB_OFFLINE=1` 会阻止网络访问。如果模型未缓存，例如在精简 CI 镜像中，本单元会
# 跳过第三层，确定性匹配与 fuzzy matching 两层仍可独立运行。


# %%
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

embedding_model = None
try:
    from sentence_transformers import SentenceTransformer

    embedding_model = SentenceTransformer(EMBED_MODEL)
except Exception as exc:  # 离线且无缓存，或缺少可选依赖。
    print(
        f"[skip] embedding model '{EMBED_MODEL}' unavailable ({type(exc).__name__}); "
        "showing deterministic + fuzzy stages only. Pre-cache the model to run Stage 3."
    )


def embedding_match(
    query: str,
    candidates: list[str],
    model,
    candidate_embeddings: np.ndarray | None = None,
    candidates_norm: list[str] | None = None,
) -> tuple[str | None, float]:
    """按 embedding cosine similarity 返回最近 reference name。

    名称先按同一规则规范化。Embedding 做 L2 normalization 后，dot product 即 cosine。
    本函数始终返回最近候选，不含 abstention threshold。
    """
    if model is None:
        return None, 0.0

    if candidates_norm is None:
        candidates_norm = [normalize_company_name(c) for c in candidates]
    if candidate_embeddings is None:
        candidate_embeddings = model.encode(candidates_norm, normalize_embeddings=True)

    query_emb = model.encode([normalize_company_name(query)], normalize_embeddings=True)[0]
    sims = candidate_embeddings @ query_emb
    best = int(np.argmax(sims))
    return candidates[best], float(sims[best])


# %%
# 并排比较 fuzzy 与 embedding 的最近候选。
if embedding_model is not None:
    ref_norm = [normalize_company_name(c) for c in reference_names]
    ref_embeddings = embedding_model.encode(ref_norm, normalize_embeddings=True)

    print(f"{'Query':<27}{'Fuzzy':<22}{'Embedding':<22}{'cos':>5}")
    print("-" * 76)
    for name in test_names:
        fz_match, _ = fuzzy_match_company(name, reference_names, threshold=70)
        em_match, em_score = embedding_match(
            name,
            reference_names,
            embedding_model,
            candidate_embeddings=ref_embeddings,
            candidates_norm=ref_norm,
        )
        print(f"{name:<27}{str(fz_match):<22}{str(em_match):<22}{em_score:>5.2f}")

# %% [markdown]
# ### Embedding 增加了什么，又会在哪些地方误导
#
# 模糊匹配完全漏掉的两个查询，可以通过 embedding 找回：
#
# - **`Amazon Web Services` -> Amazon.com**（cos 约 0.65）：规范化后没有共享 token，
#   因此 fuzzy matching 不返回结果，但两个名称在语义上接近。
# - **`msft` -> Microsoft**（cos 约 0.53）：ticker 与公司名称没有共享字符，embedding 仍把它
#   放到正确实体附近。
#
# 其他找回的名称，包括 `Apple Computer`、`Tesla Motors`、`Alphabet Inc Class A`，
# fuzzy matching 也可以匹配，因为规范名称是其 token 子集。Embedding 在这些结果上只是一致，
# 真正增加的价值来自上面两个案例。
#
# 公司更名和子公司关系是该方法失效的地方，分数清楚地说明了原因：
#
# - **`Google LLC` -> Microsoft**（cos 约 0.38）是明确的 **错误**。Google 与 Alphabet 在语言上
#   没有相似性；母子公司关系是公司事实，不是字符串属性。
# - **`Facebook Inc` -> Meta Platforms**（cos 约 0.35）是 *正确* 结果，但分数却 **低于错误的
#   Google 匹配**。用于识别更名的信号比错误匹配背后的信号更弱，因此不存在一个阈值可以把
#   低置信度的正确匹配与错误匹配分开。
#
# 无法分离才是这里的结论。高置信度错误匹配会在不易察觉的情况下污染所有下游连接；而模型
# 恰好在 master database 应负责跟踪的更名、子公司和 ticker 重分配案例上最不可靠。
# Embedding 可扩展概率匹配阶段，处理改写和缩写，但不能替代以 security master 为键的人工维护
# alias layer。后者应显式记录每项映射，而不是推断映射。

# %% [markdown]
# ## 6. 构建 Master Security Database
#
# 生产级实体解析系统会维护一个 master database，用于：
# 1. 连接所有标识符类型
# 2. 跟踪名称随时间的变化
# 3. 把子公司映射到母公司
# 4. 保存概率匹配的置信度分数


# %%
class MasterSecurityDatabase:
    """
    用于实体解析的证券主数据库。

    维护公司名称与标识符之间的 canonical mapping，并支持更名、子公司和置信度跟踪。

    注意：内部使用 list 累积，避免反复调用 ``pl.concat()`` 产生 O(N²) 内存复制；
    DataFrame 采用延迟物化。
    """

    def __init__(self):
        # 使用 list 累积，避免 O(N²) concat 反模式
        self._entity_storage: list[dict] = []
        self._variant_storage: list[dict] = []
        self._entities_df: pl.DataFrame | None = None
        self._variants_df: pl.DataFrame | None = None
        self._next_id = 1

    @property
    def entities(self) -> pl.DataFrame:
        """延迟物化 entities DataFrame。"""
        if self._entities_df is None or len(self._entity_storage) > 0:
            if self._entity_storage:
                new_df = pl.DataFrame(self._entity_storage)
                if self._entities_df is not None:
                    self._entities_df = pl.concat([self._entities_df, new_df])
                else:
                    self._entities_df = new_df
                self._entity_storage = []
            elif self._entities_df is None:
                # 返回 schema 正确的空 DataFrame
                self._entities_df = pl.DataFrame(
                    schema={
                        "entity_id": pl.Int64,
                        "canonical_name": pl.Utf8,
                        "ticker": pl.Utf8,
                        "cik": pl.Utf8,
                        "lei": pl.Utf8,
                        "figi": pl.Utf8,
                        "parent_entity_id": pl.Int64,
                        "is_active": pl.Boolean,
                    }
                )
        return self._entities_df

    @property
    def name_variants(self) -> pl.DataFrame:
        """延迟物化 name_variants DataFrame。"""
        if self._variants_df is None or len(self._variant_storage) > 0:
            if self._variant_storage:
                new_df = pl.DataFrame(self._variant_storage)
                if self._variants_df is not None:
                    self._variants_df = pl.concat([self._variants_df, new_df])
                else:
                    self._variants_df = new_df
                self._variant_storage = []
            elif self._variants_df is None:
                # 返回 schema 正确的空 DataFrame
                self._variants_df = pl.DataFrame(
                    schema={
                        "entity_id": pl.Int64,
                        "name_variant": pl.Utf8,
                        "valid_from": pl.Date,
                        "valid_to": pl.Date,
                        "is_primary": pl.Boolean,
                    }
                )
        return self._variants_df

    def add_entity(
        self,
        canonical_name: str,
        ticker: str,
        cik: str = None,
        lei: str = None,
        figi: str = None,
        name_variants: list[str] = None,
        parent_entity_id: int = None,
    ) -> int:
        """向数据库添加新实体。"""
        entity_id = self._next_id
        self._next_id += 1

        # 累积到 list，单次 O(1)，避免 concat 的 O(N) 开销
        self._entity_storage.append(
            {
                "entity_id": entity_id,
                "canonical_name": canonical_name,
                "ticker": ticker,
                "cik": cik,
                "lei": lei,
                "figi": figi,
                "parent_entity_id": parent_entity_id,
                "is_active": True,
            }
        )

        # 添加名称变体
        all_names = [canonical_name] + (name_variants or [])
        for i, name in enumerate(all_names):
            self._variant_storage.append(
                {
                    "entity_id": entity_id,
                    "name_variant": name,
                    "valid_from": None,
                    "valid_to": None,
                    "is_primary": i == 0,
                }
            )

        return entity_id

    def resolve(self, query: str, identifier_type: str = None, threshold: int = 80) -> dict | None:
        """
        将公司名称或标识符解析为 canonical entity。

        返回实体信息；未找到匹配项时返回 None。
        """
        # 阶段 1：按标识符进行确定性匹配
        if identifier_type and identifier_type in self.entities.columns:
            matches = self.entities.filter(pl.col(identifier_type) == query)
            if len(matches) > 0:
                return {
                    "entity_id": matches["entity_id"][0],
                    "canonical_name": matches["canonical_name"][0],
                    "ticker": matches["ticker"][0],
                    "match_method": f"deterministic:{identifier_type}",
                    "confidence": 100,
                }

        # 阶段 2：按名称变体进行模糊匹配
        all_variants = self.name_variants["name_variant"].to_list()
        match, score = fuzzy_match_company(query, all_variants, threshold=threshold)

        if match:
            # 查找该名称变体对应的实体
            variant_row = self.name_variants.filter(pl.col("name_variant") == match)
            entity_id = variant_row["entity_id"][0]
            entity = self.entities.filter(pl.col("entity_id") == entity_id)

            return {
                "entity_id": entity_id,
                "canonical_name": entity["canonical_name"][0],
                "ticker": entity["ticker"][0],
                "match_method": "fuzzy:name_variant",
                "confidence": score,
                "matched_variant": match,
            }

        return None


# 构造示例证券主数据库
msdb = MasterSecurityDatabase()

# 添加实体及其名称变体
msdb.add_entity(
    "Microsoft Corporation",
    "MSFT",
    cik="0000789019",
    name_variants=["Microsoft Corp", "Microsoft Inc", "MSFT"],
)

msdb.add_entity(
    "Apple Inc.",
    "AAPL",
    cik="0000320193",
    name_variants=["Apple Computer", "Apple Computer Inc", "AAPL"],
)

msdb.add_entity(
    "Meta Platforms Inc.",
    "META",
    cik="0001326801",
    name_variants=["Facebook Inc", "Facebook", "Meta", "META"],
)

msdb.add_entity(
    "Alphabet Inc.",
    "GOOGL",
    cik="0001652044",
    name_variants=["Google Inc", "Google LLC", "GOOGL", "GOOG"],
)

# 测试解析结果
test_queries = [
    ("0000789019", "cik"),  # 确定性匹配
    ("Facebook", None),  # 模糊匹配：旧名称
    ("Google LLC", None),  # 模糊匹配：子公司名称
    ("MSFT", None),  # 模糊匹配：将 ticker 作为名称
    ("Unknown Corp", None),  # 无匹配项
]

print("Master Database Resolution Results:")
for query, id_type in test_queries:
    result = msdb.resolve(query, identifier_type=id_type)
    if result:
        print(
            f"[OK]   {query!r:18}  -> {result['canonical_name']:24}  "
            f"({result['match_method']}, conf: {result['confidence']})"
        )
    else:
        print(f"[FAIL] {query!r:18}  -> No match")

# %% [markdown]
# ## 7. 示例：匹配另类数据名称
#
# 实际名称会包含 rename、subsidiary、ticker confusion 和特殊字符。下面只演示 fuzzy
# matching；若没有 alias history，它不会自动恢复这些企业关系。
#
# 将模拟的 job posting 公司名称匹配到 reference table。

# %%
# 构造名称不统一的模拟另类数据。
alt_data_companies = pl.DataFrame(
    {
        "source_id": range(1, 11),
        "raw_company_name": [
            "Microsoft Corporation - Redmond",
            "APPLE INC",
            "GOOGLE",
            "amazon.com",
            "Facebook, Inc.",
            "NVIDIA Corp",
            "Tesla Motors Inc",
            "Berkshire Hathaway",
            "JP Morgan Chase",
            "J&J",
        ],
        "job_postings": [150, 200, 180, 300, 120, 80, 90, 50, 160, 70],
    }
)


def batch_resolve(
    df: pl.DataFrame, name_column: str, reference_names: list[str], threshold: int = 75
) -> pl.DataFrame:
    """
    批量解析 DataFrame 中的公司名称。

    预先对候选名称进行一次规范化，避免 $O(N\times M)$ 次字符串操作。

    说明：为便于教学，这里使用 ``iter_rows()``，可以清楚看到实体解析中每行发生的操作。
    对超过 10,000 行的生产系统，可考虑使用 ``map_elements()``，或采用向量化操作进行
    批处理。这里的关键优化是在循环外只规范化一次候选名称，将复杂度从 $O(N\times M)$
    降为 $O(N+M)$。
    """
    results = []

    # 候选集只做一次字符串规范化。
    candidates_norm, candidates_orig = prepare_candidates(reference_names)

    for row in df.iter_rows(named=True):
        name = row[name_column]
        match, score = fuzzy_match_company(
            name, candidates_orig, threshold=threshold, candidates_norm=candidates_norm
        )

        results.append(
            {
                **row,
                "matched_name": match,
                "match_score": score,
                "match_status": "matched" if match else "unmatched",
            }
        )

    return pl.DataFrame(results)


# 执行示例匹配。
alt_data_to_resolve = alt_data_companies
resolved_alt_data = batch_resolve(
    alt_data_to_resolve,
    "raw_company_name",
    reference_securities["company_name"].to_list(),
    threshold=70,
)

resolved_alt_data.select(
    ["source_id", "raw_company_name", "matched_name", "match_score", "job_postings"]
)

# %% [markdown]
# ## 8. 评估 Match Quality
#
# 始终评估实体解析质量：
# - **Precision**：匹配结果中有多少比例正确？
# - **Recall**：真实匹配中有多少比例被找到？
# - **F1 Score**：precision 与 recall 的调和平均数

# %%
match_stats = resolved_alt_data.group_by("match_status").agg(
    [pl.len().alias("count"), pl.mean("match_score").alias("avg_score")]
)
match_stats

# %%
# Score 分布
fig = px.histogram(
    resolved_alt_data.to_pandas(),
    x="match_score",
    nbins=20,
    title="Distribution of Match Scores",
    labels={"match_score": "Fuzzy Match Score", "count": "Count"},
)
fig.add_vline(x=75, line_dash="dash", line_color="red", annotation_text="Threshold (75)")
fig.show()

# %% [markdown]
# ## 小结
#
# **分层匹配**：确定性匹配（CIK、LEI、FIGI）-> 概率匹配（模糊字符串）-> embedding，
# 每一层处理前一层无法解决的问题
#
# **算法选择**：`token_set_ratio` 用于词序变化，`partial_ratio` 用于子串
#
# **Embedding 是扩展，不是替代**：cosine similarity 可以找回 fuzzy matching 漏掉的改写和
# ticker，例如 Amazon Web Services、msft；但更名与子公司关系的分数较低且无法分离，真正的
# 解决方案是以 security master 为键的人工维护 alias table
#
# **阈值**：85+ 用于提高 precision，70-80 用于提高 coverage，但都需要验证
#
# **库**：`rapidfuzz`（本例使用的 C-backed scorer）、`sentence-transformers`
# （`all-MiniLM-L6-v2` embedding）、`polars`（数据处理）
