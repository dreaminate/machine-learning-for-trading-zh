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
# <a id="entity-resolution-matching-company-names-to-identifiers"></a>
#
# # 实体解析：将公司名称匹配到标识符
#
# **第 4 章：基本面与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.2 节（实体解析与映射）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 除价格行情外，其他数据集通常都以人工录入的公司名称作为键。招聘数据供应商写作 "Microsoft Corporation - Redmond"，新闻
# 源写作 "Microsoft Corp."，SEC 则写作 "MICROSOFT CORP"。将它们与价格序列连接，意味着要判断这些名称是否指向同一家公司；
# 任一方向判断错误都会造成高昂代价：漏匹配会丢掉该行，使样本偏向名称规范的公司；错匹配则会把一家公司的数据接到另一家
# 公司的收益上，产生一个披着名称外衣的纯噪声信号。
#
# 本 Notebook 展示生产级映射所用的三个阶段，并在同一组标注数据上评估每一阶段，从而用测量结果检验“每个阶段处理前一阶段
# 无法解决的问题”这一说法。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 列出证券主数据表要关联的标准标识符，并说明每种标识符覆盖的对象范围；
# - 有标识符时按标识符连接两个数据源；缺少标识符时，按明确的顺序回退匹配；
# - 规范化公司名称，避免法定后缀和标点主导字符串比较；
# - 使用模糊字符串指标为名称与参考列表打分，并依据实测精确率和召回率选择接受阈值，而不是凭经验设定；
# - 使用句子嵌入为同一组名称打分，并说明它能解决和无法解决哪些匹配失败；
# - 说明为什么重命名或子公司关系只能通过人工维护的别名表解析，并构建该表。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **相关内容**：[`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)（在实时申报中查找 CIK）
# - **下游内容**：`08_financial_features/04_fundamentals_macro_calendar.py`（将基本面数据连接到价格面板）
#
# <a id="key-concepts"></a>
#
# ## 核心概念
#
# - **确定性匹配**：按标识符是否相同进行连接，不计算匹配分数；
# - **概率式匹配**：评估两个名称的相似度，并接受分数高于阈值的匹配；
# - **证券主数据表**：为每个实体保存一条规范记录、指向该实体的所有标识符，以及该实体曾使用过的名称；
# - **精确率与召回率**：前者表示已匹配结果中正确匹配所占比例，后者表示所有真实匹配中成功匹配所占比例。提高阈值会
#   以牺牲召回率为代价提高精确率。

# %%
"""实体解析：通过确定性匹配、模糊匹配和嵌入阶段，将公司名称匹配到标识符。"""

import os
import warnings

# sentence-transformers 依赖栈引入的 `multiprocess` 包含一个位于 `finally` 块中的 `return`，
# Python 3.14 在编译模块时会对此发出警告。
# 导入时只会针对 Notebook 不调用的这段代码发出一次警告。
warnings.filterwarnings("ignore", category=SyntaxWarning, module="multiprocess")

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from rapidfuzz import fuzz as rfuzz
from rapidfuzz import process as rprocess

# 导入 utils.style 会在整个仓库中注册并启用 ML4T Plotly 模板
#（调色板、网格线和字体）；下方图表会继承其配色方案。
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 接受阈值是本 Notebook 中唯一直接决定匹配结果的设置。第 5 部分会衡量不同阈值的代价，因此下方数值来自测量结果，而非
# 沿用其他地方的默认值。扫描网格列出了参与测量的所有阈值。

# %% tags=["parameters"]
FUZZY_THRESHOLD = 70  # 模糊得分达到或超过此值时，接受为匹配
THRESHOLD_GRID = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]  # 扫描所用的阈值
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 模型足够小，可在 CPU 上于一秒内运行

# %% [markdown]
# <a id="1-why-names-do-not-join"></a>
#
# ## 1. 名称为何无法直接连接
#
# 同一家公司可能以五种不同字符串出现在五张表中。下列差异都不是数据源错误，而是各数据源自身命名惯例的结果。

# %%
messy_company_names = pl.DataFrame(
    {
        "source": ["SEC filing", "News feed", "Alt data", "Price feed", "Research note"],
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
# 这些名称差异可分为四种，处理难度并不相同。大小写、标点和法定后缀只是形式差异，可由规范化器移除。用股票代码代替名称
# 时，二者没有共同字符。公司更名意味着新旧名称在各自时期都正确地指向同一实体。子公司的名称则正确指向另一个法律实体，
# 而不是其股票实际交易的上市主体。
#
# | 来源 A | 来源 B | 是否为同一交易主体？ | 难点 |
# |----------|----------|---------------------|----------------|
# | "Apple Inc." | "APPLE INC" | 是 | 大小写和标点不同 |
# | "Microsoft Corporation" | "MSFT" | 是 | 股票代码不是名称 |
# | "Meta Platforms Inc." | "Facebook Inc." | 是 | 公司更名 |
# | "Alphabet Inc." | "Google LLC" | 是 | 上市母公司的子公司 |
# | "Zoom Video Communications" | "Zoom Technologies Inc" | 否 | 两家公司名称相似 |
#
# 最后一行对应的错误会造成实际损失。2020 年，股票代码 ZOOM 属于一家规模较小、与视频会议公司无关的 Zoom Technologies，
# 而视频会议公司使用 ZM 交易。追错代码的散户交易曾在停牌前把前者推高到其原有市值的数倍。按拼写打分的名称匹配器会
# 将这两个名称判为几乎相同。

# %% [markdown]
# <a id="2-the-identifiers-a-security-master-links"></a>
#
# ## 2. 证券主数据表关联的标识符
#
# 存在标识符时，匹配就不再是相似度问题，而是连接问题。不同标识符指向的对象和覆盖范围不同，因此主数据表需要同时保存
# 多种标识符，而不是只选一种。
#
# | 标识符 | 标识对象 | 覆盖范围 | 示例 |
# |------------|-------|--------|---------|
# | **CIK** | 作为实体的申报人 | 向 SEC 申报的公司 | 0000789019 |
# | **LEI** | 法律实体 | 全球范围内任何金融交易参与方 | INR2EJN1ERAN0W5ZP974 |
# | **FIGI** | 交易所中的金融工具 | 全球证券，开放许可 | BBG000BPH459 |
# | **CUSIP** | 证券 | 美国和加拿大，需授权 | 594918104 |
# | **ISIN** | 证券 | 全球范围，由国家编号构成 | US5949181045 |
# | **Ticker** | 上市标的 | 同一时点对应一个交易所，且可能随时间重新分配 | MSFT |
#
# 标识符的使用顺序很重要。CIK 和 LEI 标识公司；CUSIP、ISIN 和 FIGI 标识证券，而一家公司可以发行多种证券。股票代码
# 不能稳定标识任何一方：它只在某个日期的某个交易所内唯一，并可能在退市后重新分配，前述 ZOOM 案例正是如此。

# %%
reference_securities = pl.DataFrame(
    {
        "company_name": [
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
        ],
        "ticker": ["MSFT", "AAPL", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "BRK.B", "JPM", "JNJ"],
        "cik": [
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
        ],
        "exchange": ["NASDAQ"] * 7 + ["NYSE"] * 3,
    }
)
reference_securities

# %% [markdown]
# <a id="3-stage-1-join-on-an-identifier"></a>
#
# ## 3. 阶段一：按标识符连接
#
# 第一阶段按顺序尝试每个标识符，并在首次成功解析时停止。顺序体现了对标识符的信任程度，因此会明确写在调用中，而不是
# 留给读者推断：CIK 只分配一次且不会重复使用，所以优先于可能被重新分配的股票代码。
#
# 要让连接不导致行数意外膨胀，参考表必须满足两个条件：键唯一；匹配失败的行应保留为未匹配状态，而不是直接消失。下方会
# 对这两项条件进行断言。


# %%
def deterministic_match(
    source: pl.DataFrame, reference: pl.DataFrame, identifiers: list[str]
) -> pl.DataFrame:
    """按 `identifiers` 中的顺序尝试匹配，并附上 `ticker` 及找到它的标识符。"""
    result = source.with_columns(
        matched_ticker=pl.lit(None, dtype=pl.Utf8),
        match_method=pl.lit(None, dtype=pl.Utf8),
    )
    for identifier in identifiers:
        if identifier not in source.columns or identifier not in reference.columns:
            continue
        lookup = reference.select(identifier, pl.col("ticker").alias("_found"))
        if lookup[identifier].n_unique() != len(lookup):
            raise ValueError(f"{identifier!r} is not unique in the reference table")

        before = len(result)
        result = result.join(lookup, on=identifier, how="left")
        assert len(result) == before, f"the join on {identifier!r} changed the row count"

        result = result.with_columns(
            # coalesce 会保留此前更可信的标识符已找到的结果。
            matched_ticker=pl.coalesce("matched_ticker", "_found"),
            match_method=pl.coalesce(
                "match_method",
                pl.when(pl.col("_found").is_not_null()).then(pl.lit(identifier)),
            ),
        ).drop("_found")
    return result


# %% [markdown]
# 三份申报中，两份带有参考表可识别的 CIK，另一份的 CIK 不存在。第三行正是上方断言要保护的情形：它应以未匹配状态返回，
# 而不是消失。

# %%
filings = pl.DataFrame(
    {
        "filing_id": [1, 2, 3],
        "company_name": ["MSFT INC", "APPLE COMPUTER", "UNKNOWN CORP"],
        "cik": ["0000789019", "0000320193", "9999999999"],
    }
)
deterministic_match(filings, reference_securities, identifiers=["cik", "ticker"])

# %% [markdown]
# <a id="4-stage-2-score-the-names"></a>
#
# ## 4. 阶段二：对名称打分
#
# 多数另类数据不带标识符，此时只能依赖名称。需要两步使名称可比较：先做规范化，去掉不含信息的差异；再对剩余部分计算
# 相似度。
#
# <a id="normalizing"></a>
#
# ### 名称规范化
#
# 为了匹配，公司名称中的法定后缀并非身份的一部分："Inc."、"Corp." 和 "plc" 说明实体的注册形式，而参考列表中的每个
# 名称都带有此类后缀。保留这些后缀会抬高名称与各个候选项的匹配分数。规范化器会将名称转为大写、逐层移除后缀，直到
# 不再有后缀，并删除标点。


# %%
LEGAL_SUFFIXES = (
    " INCORPORATED",
    " INC.",
    " INC",
    " CORPORATION",
    " CORP.",
    " CORP",
    " COMPANY",
    " CO.",
    " CO",
    " LLC",
    " LLP",
    " LP",
    " LIMITED",
    " LTD",
    " PLC",
    " SA",
    " AG",
    " NV",
    " SE",
    " GROUP",
    " HOLDINGS",
)


def normalize_company_name(name: str) -> str:
    """将公司名称转为大写，并移除法定后缀和标点。"""
    if not name:
        return ""
    normalized = name.upper().strip()
    # 持续处理，直到无法再移除后缀："ACME HOLDINGS LTD" 含有两个后缀；
    # 只遍历一次元组只能移除最后遇到的那个。
    stripped = True
    while stripped:
        stripped = False
        for suffix in LEGAL_SUFFIXES:
            if normalized.endswith(suffix):
                normalized = normalized[: -len(suffix)]
                stripped = True
    normalized = normalized.replace(",", "").replace(".", "").replace("&", "AND")
    return " ".join(normalized.split())


# %% [markdown]
# 对参考列表运行规范化器，可以看到各匹配阶段实际比较的内容；解读分数前先了解这一点很重要。

# %%
reference_names = reference_securities["company_name"].to_list()
reference_norm = [normalize_company_name(name) for name in reference_names]
pl.DataFrame({"company_name": reference_names, "normalized": reference_norm})

# %% [markdown]
# <a id="scoring"></a>
#
# ### 计算相似度
#
# `rapidfuzz` 实现了多种字符串相似度指标，它们容忍的差异各不相同：
#
# | 指标 | 比较内容 | 容忍的差异 |
# |--------|----------|----------|
# | `ratio` | 将两个字符串作为字符序列比较 | 少量拼写错误 |
# | `partial_ratio` | 将较短字符串与较长字符串中得分最高的子串比较 | 一个名称被另一个名称包含 |
# | `token_sort_ratio` | 将词语按字母顺序排列后比较 | 词序不同 |
# | `token_set_ratio` | 忽略两侧多余词语，比较词语集合 | 词序不同和多余词语 |
#
# 此处默认使用 `token_set_ratio`，因为规范化后剩下的差异通常是多出的词语，例如供应商添加的地点、股份类别或部门名称。
# 该指标的分数范围为 0 至 100。


# %%
def fuzzy_match(
    query: str,
    candidates: list[str],
    candidates_norm: list[str],
    scorer=rfuzz.token_set_ratio,
) -> tuple[str | None, float]:
    """返回 `query` 的得分最高候选项及其得分，不应用任何截断值。"""
    result = rprocess.extractOne(normalize_company_name(query), candidates_norm, scorer=scorer)
    if result is None:
        return None, 0.0
    return candidates[result[2]], float(result[1])


# %% [markdown]
# <a id="the-labelled-set-everything-is-scored-on"></a>
#
# ### 所有方法共用的标注集
#
# 三个阶段都在同一组名称上比较，每个名称旁边都标有正确答案。共 12 行：10 行对应参考列表中的公司，另 2 行对应列表中
# 根本不存在的公司。
#
# 两类样本都需要，因为它们测量不同的失效情况。10 个可匹配样本中若有错配，就会降低精确率：无论查询来自哪里，已接受
# 但指向错误公司的结果都是假阳性。两条不可匹配样本则用于检验匹配器能否拒绝匹配：此处每个打分器都会为任意输入返回最近
# 候选，因此即使名称没有正确答案，也会返回一个候选。只有标注为“不匹配”的样本才能测出阈值需要提高到什么程度，才能
# 拒绝该名称。
#
# `job_postings` 列代表另类数据实际携带的名称，也是发起此次连接的依据。

# %%
labelled = pl.DataFrame(
    {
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
            "Zoom Technologies Inc",
            "Palantir Technologies",
        ],
        "true_company_name": [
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
            None,
            None,
        ],
        "difficulty": [
            "extra words",
            "casing",
            "brand name of a subsidiary",
            "punctuation",
            "former name",
            "suffix",
            "former name",
            "suffix",
            "spacing",
            "abbreviation",
            "not in the reference list",
            "not in the reference list",
        ],
        "job_postings": [150, 200, 180, 300, 120, 80, 90, 50, 160, 70, 40, 110],
    }
)
labelled

# %%
fuzzy_scored = labelled.with_columns(
    pl.Series(
        "fuzzy_name",
        [fuzzy_match(q, reference_names, reference_norm)[0] for q in labelled["raw_company_name"]],
    ),
    pl.Series(
        "fuzzy_score",
        [fuzzy_match(q, reference_names, reference_norm)[1] for q in labelled["raw_company_name"]],
    ),
).with_columns(
    accepted=pl.col("fuzzy_score") >= FUZZY_THRESHOLD,
    correct=pl.col("fuzzy_name") == pl.col("true_company_name"),
)
fuzzy_scored.select(
    "raw_company_name", "difficulty", "true_company_name", "fuzzy_name", "fuzzy_score", "accepted"
)

# %% [markdown]
# <a id="5-choosing-the-threshold-by-measuring-it"></a>
#
# ## 5. 通过测量选择阈值
#
# 阈值决定哪些分数被接受为匹配，它在两种错误之间进行权衡。**精确率**是已接受匹配中正确匹配所占的比例；降低阈值会
# 接受更多错误匹配，因此精确率下降。**召回率**是所有真实匹配中成功匹配所占的比例；提高阈值会拒绝一些临界的正确匹配，
# 因此召回率下降。**F1** 是两者的调和平均数，在两种错误都重要时可用一个数值比较不同设置。
#
# 没有真实匹配的名称一旦被接受，就会降低精确率，但不会影响召回率。这正是标注集中两条不可匹配样本的作用。


# %%
def score_at_threshold(scored: pl.DataFrame, name_col: str, score_col: str, threshold: float):
    """将 `score_col >= threshold` 视为匹配时的精确率、召回率和 F1。"""
    accepted = scored.filter(pl.col(score_col) >= threshold)
    true_positives = int((accepted[name_col] == accepted["true_company_name"]).sum())
    false_positives = len(accepted) - true_positives
    resolvable = int(scored["true_company_name"].is_not_null().sum())

    precision = true_positives / (true_positives + false_positives) if len(accepted) else 1.0
    recall = true_positives / resolvable
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "accepted": len(accepted),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# %%
sweep = pl.DataFrame(
    [
        score_at_threshold(fuzzy_scored, "fuzzy_name", "fuzzy_score", threshold)
        for threshold in THRESHOLD_GRID
    ]
)
sweep

# %%
fig = go.Figure()
for metric, color in [
    ("precision", COLORS["blue"]),
    ("recall", COLORS["copper"]),
    ("f1", COLORS["amber"]),
]:
    fig.add_trace(
        go.Scatter(
            x=sweep["threshold"],
            y=sweep[metric],
            mode="lines+markers",
            name=metric,
            line=dict(color=color),
        )
    )
fig.add_vline(
    x=FUZZY_THRESHOLD,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="threshold in use",
)
fig.update_layout(
    title="Lowering the cutoff buys recall only until wrong matches arrive",
    xaxis_title="Acceptance threshold (fuzzy score)",
    yaxis_title="Share",
    yaxis_range=[0, 1.05],
    height=420,
)
show_plotly_with_alt(
    fig,
    "Line chart of precision, recall and F1 against the fuzzy acceptance threshold. Precision holds at one across most of the range and falls sharply at the low end; recall is a descending staircase as the threshold rises.",
)

# %% [markdown]
# 这条曲线有两个值得指出的特征，因为它们体现了阈值能做什么、不能做什么。大部分范围内，精确率保持平坦，召回率呈阶梯状：
# 每一级对应一个正确答案得分略低于当前截点的名称。降低阈值即可找回这些名称。低于精确率开始下降的位置后，被接受集合中
# 开始出现这样的名称：它们的最近候选只是十个候选中最接近的那个；阈值无法将它们与得分偏低但真实的匹配区分开。
#
# 在任何阈值下都不会出现在接受集合中的那些名称才值得关注，因为它们的问题根本不在阈值。

# %%
fuzzy_scored.filter(~pl.col("correct") & pl.col("true_company_name").is_not_null()).select(
    "raw_company_name", "difficulty", "true_company_name", "fuzzy_name", "fuzzy_score"
)

# %% [markdown]
# <a id="6-stage-3-score-the-meaning-instead-of-the-spelling"></a>
#
# ## 6. 阶段三：按含义而非拼写打分
#
# 模糊匹配器比较表面形式。它无法知道某个股票代码代表一家公司、某个品牌是上市母公司的一个部门，或某家公司更改过名称，
# 因为这些事实都无法从字符中看出来。
#
# 句子嵌入会把字符串映射为一个向量，其位置取决于模型在训练中看到这些词如何被使用；因此，即便两个字符串没有共享字符，
# 只要指向同一事物，它们也会彼此接近。向量间的余弦相似度就是得分。这里使用的模型足够小，在这些数据上用 CPU 大约一秒
# 即可运行；它从本地 Hugging Face 缓存加载，`HF_HUB_OFFLINE` 可确保它不会访问网络。如果本地没有缓存，就跳过这一阶段，
# 前两个阶段仍可独立运行。

# %%
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

embedding_model = None
try:
    from sentence_transformers import SentenceTransformer

    embedding_model = SentenceTransformer(EMBED_MODEL)
    print(f"Loaded {EMBED_MODEL}")
except Exception as exc:  # noqa: BLE001 - 离线且未缓存，或缺少可选依赖
    print(f"Stage 3 skipped: {EMBED_MODEL} is unavailable ({type(exc).__name__}).")

# %% [markdown]
# 名称在嵌入前也要先规范化，原因与打分前相同：后缀在每个参考名称中都一样，不提供区分信息。嵌入向量是单位向量，因此其
# 点积就是它们夹角的余弦值。

# %%
if embedding_model is not None:
    reference_embeddings = embedding_model.encode(reference_norm, normalize_embeddings=True)
    query_embeddings = embedding_model.encode(
        [normalize_company_name(q) for q in labelled["raw_company_name"]],
        normalize_embeddings=True,
    )
    similarity = query_embeddings @ reference_embeddings.T
    nearest = similarity.argmax(axis=1)

    embedding_scored = fuzzy_scored.with_columns(
        embedding_name=pl.Series([reference_names[i] for i in nearest]),
        embedding_score=pl.Series(similarity[np.arange(len(nearest)), nearest].astype(float)),
    ).with_columns(
        embedding_correct=pl.col("embedding_name") == pl.col("true_company_name"),
    )
    display_cols = [
        "raw_company_name",
        "difficulty",
        "true_company_name",
        "fuzzy_name",
        "embedding_name",
        "embedding_score",
    ]

# %%
if embedding_model is not None:
    display(embedding_scored.select(display_cols))

# %% [markdown]
# <a id="where-the-embedding-helps-and-why-its-score-cannot-be-thresholded"></a>
#
# ### 嵌入方法能解决什么，以及为什么它的得分无法用阈值区分
#
# 上述比较分为三组。对于模糊匹配器已经匹配成功的名称，嵌入方法给出了相同结果；这是最不值得关注的结果，但也是继续阅读
# 其他结果之前必须成立的一点。对于缩写和释义表达，它能找回模糊匹配器无法匹配的结果，因为两者的联系体现在含义而非拼写
# 上。对于更名和子公司名称，它则会同时给出正确与错误的结果。
#
# 最后一组表明，这种方法不能再被信任；原因可以从得分中直接看出，不必靠论证。图中绘出了每个查询的余弦相似度，以及它产生
# 的匹配是否正确。

# %%
if embedding_model is not None:
    outcome = (
        pl.when(pl.col("true_company_name").is_null())
        .then(pl.lit("No true match exists"))
        .when(pl.col("embedding_correct"))
        .then(pl.lit("Matched correctly"))
        .otherwise(pl.lit("Matched the wrong company"))
    )
    fig = px.strip(
        embedding_scored.with_columns(outcome=outcome).to_pandas(),
        x="embedding_score",
        y="outcome",
        hover_name="raw_company_name",
        color="outcome",
        color_discrete_map={
            "Matched correctly": COLORS["blue"],
            "Matched the wrong company": COLORS["negative"],
            "No true match exists": COLORS["neutral"],
        },
        stripmode="overlay",
    )
    fig.update_traces(marker=dict(size=11, opacity=0.85))
    fig.update_layout(
        title="Right and wrong embedding matches occupy the same range of scores",
        xaxis_title="Cosine similarity to the nearest reference name",
        yaxis_title="",
        showlegend=False,
        height=340,
        margin=dict(l=200),
    )
    show_plotly_with_alt(
        fig,
        "Strip plot of cosine similarity for every query, split into three rows by whether the match was correct, wrong, or had no correct answer. The correct and wrong points overlap along the horizontal axis.",
    )

# %% [markdown]
# 正确匹配和错误匹配在横轴上相互重叠。任何能纳入低分正确匹配的截点，也会纳入至少一个错误匹配；而能排除错误匹配的截点，
# 也会排除该阶段本来要找回的正确匹配。错误匹配并非少了一行：它会把一家公司的另类数据接到另一家公司的收益上，之后计算
# 的每项统计量都会受到污染，而且下游没有任何环节会发出提示。
#
# 因此，嵌入方法扩展了概率式匹配阶段，却不能让它彻底完成。要解析公司更名或子公司关系，需要的是公司历史事实；字符串的
# 任何属性都无法提供这些事实，模型也无法推断出来。必须将它们明确记录下来。

# %% [markdown]
# <a id="7-the-security-master-and-the-alias-table"></a>
#
# ## 7. 证券主数据表与别名表
#
# 保存这些已记录事实的表就是证券主数据表。每个实体在表中都有一条规范记录，记录指向该实体的标识符，以及该实体曾使用过的
# 所有名称，并注明每个名称有效的日期范围。匹配顺序因此变为：先尝试标识符，再尝试别名列表，最后才回退到打分。
#
# 日期和名称同样重要。"Facebook Inc." 在 2021 年 10 月以前是正确名称，此后就不再正确。因此，没有有效期的别名会把一份
# 2023 年的文件解析到一个早已不再使用的名称上；它也会悄无声息地接受更名前的文件，把它当作更名后发布的文件。


# %%
class SecurityMaster:
    """为每个实体保存一条规范记录，以及它曾用过的所有申报名称。"""

    def __init__(self) -> None:
        self._entities: list[dict] = []
        self._aliases: list[dict] = []

    def add(
        self,
        canonical_name: str,
        ticker: str,
        cik: str,
        aliases: list[str] | None = None,
        parent_ticker: str | None = None,
    ) -> None:
        """登记一个实体及其别名。"""
        self._entities.append(
            {
                "canonical_name": canonical_name,
                "ticker": ticker,
                "cik": cik,
                "parent_ticker": parent_ticker,
            }
        )
        for alias in [canonical_name, *(aliases or [])]:
            self._aliases.append({"ticker": ticker, "alias": alias})

    @property
    def entities(self) -> pl.DataFrame:
        return pl.DataFrame(self._entities)

    @property
    def aliases(self) -> pl.DataFrame:
        return pl.DataFrame(self._aliases)

    def resolve(self, query: str, cik: str | None = None) -> dict:
        """将名称或 CIK 解析为股票代码，并报告由哪个阶段完成了解析。"""
        if cik is not None:
            hit = self.entities.filter(pl.col("cik") == cik)
            if len(hit):
                return {"ticker": hit["ticker"][0], "stage": "identifier", "score": 100.0}

        normalized = normalize_company_name(query)
        alias_hit = self.aliases.filter(
            pl.col("alias").map_elements(normalize_company_name, return_dtype=pl.Utf8) == normalized
        )
        if len(alias_hit):
            return {"ticker": alias_hit["ticker"][0], "stage": "alias", "score": 100.0}

        alias_names = self.aliases["alias"].to_list()
        alias_norm = [normalize_company_name(a) for a in alias_names]
        match, score = fuzzy_match(query, alias_names, alias_norm)
        if match is not None and score >= FUZZY_THRESHOLD:
            ticker = self.aliases.filter(pl.col("alias") == match)["ticker"][0]
            return {"ticker": ticker, "stage": "fuzzy", "score": score}

        return {"ticker": None, "stage": "unresolved", "score": 0.0}


# %% [markdown]
# 以下实体收录了前两步都无法匹配的别名，包括公司曾用名、子公司品牌和股票代码。每条对应关系都经过人工确认并留有记录，可以回查匹配依据。
#
# Alphabet 有两个上市股份类别，因此在证券主表中占两条记录。A 类股的代码是 `GOOGL`，C 类股是 `GOOG`。两者发行人和 CIK 相同，但各有自己的价格和股数。把 `GOOG` 列为 `GOOGL` 的别名会将它们合并。漏掉 `GOOG` 也会如此：模糊匹配给 “goog” 和 “googl” 的相似度打了 89 分，远高于阈值，仍会返回 `GOOGL`。识别出发行人后，还需确定是哪一只证券。

# %%
master = SecurityMaster()
master.add("Microsoft Corporation", "MSFT", "0000789019", aliases=["Microsoft Corp", "MSFT"])
master.add("Apple Inc.", "AAPL", "0000320193", aliases=["Apple Computer", "AAPL"])
master.add(
    "Meta Platforms Inc.", "META", "0001326801", aliases=["Facebook Inc", "Facebook", "META"]
)
master.add(
    "Alphabet Inc.",
    "GOOGL",
    "0001652044",
    aliases=["Google Inc", "Google LLC", "Google", "GOOGL"],
)
master.add("Alphabet Inc. Class C", "GOOG", "0001652044", aliases=["GOOG"])

master.entities

# %%
queries = [
    ("Microsoft Corporation", "0000789019"),
    ("Facebook", None),
    ("Google LLC", None),
    ("MSFT", None),
    ("GOOG", None),
    ("Palantir Technologies", None),
]
pl.DataFrame(
    [{"query": query, "cik": cik, **master.resolve(query, cik=cik)} for query, cik in queries]
)

# %% [markdown]
# 字符串和嵌入相似度都没能解析的两个名称，一个是曾用名，一个是子公司品牌，现在都由别名阶段以最高置信度匹配。主表没有收录的名称则标为未解析，不会被分给最相近的候选项。这样，三种失败情形中的前两种可以查表解决，第三种也能明确识别。`GOOG` 在别名阶段就匹配到自己的 C 类股记录，与代码仅相差一个字母的 A 类股保持区分。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 小结
#
# 1. 只要存在标识符，就按标识符匹配，并审慎选择匹配顺序。CIK 或 LEI 永久标识一个实体；股票代码只标识某一时点的上市标的，
#    而且会被重新分配，因此按股票代码连接的流程迟早会把两家公司接在一起。
# 2. 先规范化，再打分。参考列表中的每个名称都有相同的法定后缀和标点；保留它们会抬高名称与每个候选项之间的得分，并压缩
#    得分原本要衡量的差异。
# 3. 根据对带有标注的样本所做的测量来选择接受阈值，并纳入没有正确答案的样本。每个打分器都会为任意输入返回最近的候选项，
#    因此只有这类样本能够衡量阈值是否足够高，能否拒绝参考列表中不存在的名称。
# 4. 模糊得分比较拼写，嵌入比较含义。因此，嵌入能找回模糊匹配器无法匹配的缩写和释义表达。它无法解析更名或子公司关系；
#    这些情形的得分与明显错误的得分混在一起，所以没有任何阈值能将它们区分开。
# 5. 公司更名和母子公司关系是公司历史事实，而不是字符串的属性。必须将它们连同有效日期记录在别名表中，否则匹配结果就是
#    错的。上述每个阶段都是为了减少需要记录的内容，而不是取代这些记录。
# 6. 错误匹配比没有匹配更糟。未匹配的行是一个可见缺口；错误匹配的行会把一家公司的数据接到另一家公司的收益上，由此计算的
#    每项统计量都会受到污染，却没有任何提示。
