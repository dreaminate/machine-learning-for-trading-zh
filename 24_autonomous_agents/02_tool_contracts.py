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
# <a id="tool-contracts-and-provenance"></a>
#
# # 工具契约与来源追溯
#
# **Docker 镜像**：`ml4t`
#
# 智能体的能力取决于工具返回的内容。在本章构建的预测系统中，搜索是唯一工具，因此搜索契约决定
# 哪些证据可以传给模型、这些证据在预测日是否已经可读，以及最终理由中的主张能否追溯到具体文档。
# 本 Notebook 将定义该契约及其上层控制措施。
#
# **学习目标**：
# - 通过协议定义搜索工具，使其提供方可替换，而无需修改智能体。
# - 按截止日期筛选结果，避免对已解决问题评分时智能体读到答案；同时将筛选器无法判定的无日期
#   结果单独区分。
# - 限制智能体可以读取哪些发布方，并在执行日志中记录策略过滤掉了多少证据。
# - 将一个工具定义转换为 Anthropic 和 OpenAI 的模式格式。
# - 阅读执行日志，了解运行时实际调用了什么，并与模型声称正在做的事情区分开来。
#
# **书中对应内容**：第 24 章第 24.4 节（工具集成：契约、控制和上下文工程）
#
# **前置条件**：[`01_react_reasoning`](01_react_reasoning.ipynb)（LLM 提供方与 ReAct 模式）。

# %%
"""工具契约与来源追溯：搜索协议、审计轨迹和域名策略。"""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import json
from datetime import date
from urllib.parse import urlparse

import polars as pl
from agent_fixtures import get_demo_question
from agent_schemas import SearchResult
from agent_tools import (
    DEFAULT_ALLOWED_DOMAINS,
    SEARCH_TOOL,
    ToolExecutor,
    create_search_client,
    format_search_results,
)

# %% tags=["parameters"]
SEARCH_PROVIDER = "mock"  # 明确使用合成契约夹具；实时检索时使用 "tavily"
MAX_RESULTS = 5

# %% [markdown]
# <a id="the-searchclient-protocol"></a>
#
# ## SearchClient 协议
#
# 本章构建的智能体只有一个工具：网页搜索。无论是 Tavily、确定性模拟客户端，还是以后增加的其他
# 提供方，都通过同一个方法签名访问：
#
# ```python
# class SearchClient(Protocol):
#     def search(
#         self, query: str, max_results: int = 5, cutoff_date: date | None = None
#     ) -> list[SearchResult]: ...
# ```
#
# 这个签名中有两点比抽象本身更重要。它返回类型明确的 `SearchResult` 对象，而不是提供方的原始
# JSON，因此下游不依赖供应商的字段名称。`cutoff_date` 也属于契约的一部分，而非事后附加，这样
# 时点筛选就由工具负责，而不必由每个调用方分别处理。

# %% [markdown]
# <a id="what-a-result-carries"></a>
#
# ### 搜索结果包含什么
#
# `SearchResult` 不仅记录证据内容，也记录其来源。**来源信息**就是这份出处记录：URL 标识发布方，
# 使主张可以追溯到原始页面；`published` 是下方筛选所依据的日期。`score` 是提供方自己的相关性
# 排名，用于排列结果，并不能说明结果是否属实。

# %%
example = SearchResult(
    title="Fed officials signal patience on rate cuts",
    url="https://federalreserve.gov/press-releases",
    snippet="Multiple FOMC members indicate no urgency to cut rates.",
    published="2025-03-05",
    score=0.96,
)
print(f"Title:     {example.title}")
print(f"URL:       {example.url}")
print(f"Published: {example.published}")
print(f"Score:     {example.score}")

# %% [markdown]
# <a id="running-a-search"></a>
#
# ## 执行搜索
#
# `SEARCH_PROVIDER` 明确指定结果来源，而不是通过推断决定。保留 `mock` 时会创建
# `MockSearchClient`，其结果是 `agent_tools.py` 中的固定字典，因此本 Notebook 在每台机器上的
# 输出都相同，且不产生费用。若指定真实提供方（本章使用 `tavily`），则必须配置该提供方的密钥；
# 缺少密钥时会报错，而不会静默回退到夹具，从而避免将合成结果误认为检索所得。
#
# 演示问题询问 NVIDIA 是否超过了 2025 财年第四季度的盈利预期，公司于 2025-02-26 发布业绩并
# 给出了答案。问题包含 **截止日期** 2025-02-20：搜索工具会强制执行此边界，丢弃该日及之后发布的
# 内容，因此智能体只能读取该日期之前已存在的信息。

# %%
search = create_search_client(SEARCH_PROVIDER)
print("Mode: SYNTHETIC contract fixture" if SEARCH_PROVIDER == "mock" else "Mode: LIVE retrieval")
print(f"Provider: {type(search).__name__}\n")

question = get_demo_question()
cutoff = date.fromisoformat(question.cutoff_date)
print(f"Question: {question.question}")
print(f"Cutoff:   {cutoff}\n")

results = search.search(
    "NVIDIA Q4 earnings expectations", max_results=MAX_RESULTS, cutoff_date=cutoff
)
print(f"Results: {len(results)}")
for r in results:
    print(f"  [{r.published or '?'}] {r.title}")
    if r.snippet:
        print(f"    {r.snippet[:100]}")

# %% [markdown]
# <a id="point-in-time-filtering"></a>
#
# ## 时点筛选
#
# 上面的问题涉及已经有结果的事件，这是唯一能用于给预测智能体评分的问题类型。但这类问题也容易
# 因意外泄漏而答对：今天在公开网络搜索“did NVIDIA beat Q4 FY2025 earnings”，第一个结果就能
# 给出答案。以这种方式评估智能体，衡量的是搜索索引，而不是预测能力。
#
# `cutoff_date` 就是防护边界。客户端会丢弃发布日期在截止日期当天或之后的结果，因此传给智能体的
# 内容都严格早于该日。问题自身的 `cutoff_date` 为 2025-02-20，而 NVIDIA 在 2025-02-26 发布业绩，
# 因此智能体只能依据最晚截至 2025-02-19 发布的信息作答，答案则在一周后公布。
#
# 只有结果带有可解析且早于截止日期的发布日期时，筛选器才会保留它；无日期内容会被丢弃，而非
# 默认可信。但筛选器无法确认网页在其标注日期时实际写了什么，也无法消除模型在训练中已知的信息。
# 截止日期使检索满足时点约束，却不能让预测本身自动满足时点约束。

# %%
# 不设截止日期进行搜索——返回所有结果
all_results = search.search("NVIDIA Q4 earnings", max_results=MAX_RESULTS)
print(f"Without cutoff: {len(all_results)} results")
for r in all_results:
    print(f"  [{r.published or '?'}] {r.title}")

print()

# 设置截止日期进行搜索——筛除未来结果
filtered_results = search.search("NVIDIA Q4 earnings", max_results=MAX_RESULTS, cutoff_date=cutoff)
print(f"With cutoff ({cutoff}): {len(filtered_results)} results")
for r in filtered_results:
    print(f"  [{r.published or '?'}] {r.title}")

# %% [markdown]
# <a id="formatting-results-for-the-agent"></a>
#
# ## 为智能体格式化结果
#
# 结果会以工具消息中的文本形式传给模型，因此格式也是契约的一部分。`format_search_results` 会
# 为每条结果编号，并将标题、URL、摘要和发布日期分别放在独立行中。URL 和日期便于模型比较一手来源
# 与博客、近期报道与过时报道，也便于将最终理由中的引文追溯到对应文档。

# %% [markdown]
# **发现**：合成筛选器会排除日期范围之外的记录。历史模拟还需要确保所用证据在预测截止日期时已
# 可获得，并评估模型的先验知识。这些夹具结果测试的是筛选器，而不是历史预测能力。

# %%
formatted = format_search_results(filtered_results)
print(formatted[:500])

# %% [markdown]
# <a id="execution-audit-trail"></a>
#
# ## 执行审计轨迹
#
# `ToolExecutor` 会包装搜索客户端并记录每次调用：查询内容、是否成功、耗时，以及提供服务的客户端。
# 这份记录会有意与智能体推理轨迹分开。推理轨迹记录模型声称自己做了什么；执行日志记录实际发生了
# 什么。排查错误预测时，通常要从两者的差异入手。

# %%
executor = ToolExecutor(search=search)

# 执行多次搜索
r1 = executor.execute_search("NVIDIA earnings Q4 2025", max_results=3, cutoff_date=cutoff)
r2 = executor.execute_search("semiconductor demand AI servers", max_results=3, cutoff_date=cutoff)
r3 = executor.execute_search("NVIDIA valuation risk", max_results=3, cutoff_date=cutoff)

print(f"Searches executed: {len(executor.execution_log)}\n")

pl.DataFrame(
    {
        "query": [entry.args.get("query", "?")[:38] for entry in executor.execution_log],
        "status": [entry.status for entry in executor.execution_log],
        "duration_ms": [round(entry.duration_ms, 1) for entry in executor.execution_log],
        "result_preview": [entry.result_preview for entry in executor.execution_log],
    }
)

# %% [markdown]
# 耗时被四舍五入为零，因为模拟客户端直接从内存字典返回结果。使用实时提供方时，同一列记录网络
# 往返时间；这是智能体大部分实际耗时所在，也需要在此设置单次调用的超时。

# %% [markdown]
# <a id="source-policy"></a>
#
# ## 来源政策
#
# 智能体可以读取哪些发布方属于研究决策，而不是提示词细节。允许列表指定哪些域名下的报道可作为
# 证据；阻止列表指定哪些域名不可以。`agent_tools.py` 中的 `apply_domain_policy` 同时实现这两种
# 策略：去除开头的 `www.` 后，按注册域及其子域匹配，因此 `reuters.com` 也涵盖
# `uk.reuters.com`。先应用阻止列表，再应用允许列表。
#
# `DEFAULT_ALLOWED_DOMAINS` 是本章的初始允许列表：通讯社、财经报纸，以及其他媒体引用其数据的
# 一手来源。

# %% [markdown]
# **观察**：这些合成调用展示的是审计记录，而非提供方延迟。应检查真实实时捕获中测得的耗时来
# 找出缓慢查询；夹具的时间不能预测实时服务表现。

# %% [markdown]
# <a id="domain-policy"></a>
#
# ## 域名策略
#
# 工具执行器会在向智能体提供结果之前，按主机名筛选返回的 URL。这是访问限制，不代表保留的来源
# 就是真实可信的证据。下方本地示例是带标签的合成域名筛选夹具。

# %%
assert len(DEFAULT_ALLOWED_DOMAINS) == 11, "DEFAULT_ALLOWED_DOMAINS count drifted"
pl.DataFrame({"allowed_domain": sorted(DEFAULT_ALLOWED_DOMAINS)})

# %% [markdown]
# <a id="custom-domain-policy---observable-enforcement"></a>
#
# ### 自定义域名策略：可观察的执行过程
#
# 此处的策略在**检索后**执行：搜索提供方返回符合查询条件的所有结果，智能体的工具层会在返回前，
# 筛掉注册域不在允许列表中（或出现在阻止列表中）的结果。下方夹具为模拟搜索预置结果，其中同时
# 含有 `reddit.com` 和 `wsj.com` URL；实例化两种策略，观察被阻止的结果如何消失。

# %%
mixed_results = [
    SearchResult(
        title="Synthetic Fed reaction on rates",
        url="https://www.reuters.com/markets/fed-reaction",
        snippet="...",
        published="2025-03-04",
        score=0.91,
    ),
    SearchResult(
        title="Synthetic WSJ analysis: NVIDIA earnings setup",
        url="https://www.wsj.com/articles/nvidia",
        snippet="...",
        published="2025-03-05",
        score=0.88,
    ),
    SearchResult(
        title="Synthetic r/wallstreetbets: NVDA hot take",
        url="https://www.reddit.com/r/wallstreetbets/x",
        snippet="...",
        published="2025-03-05",
        score=0.40,
    ),
]


def apply_domain_policy(
    items: list[SearchResult],
    *,
    allowed: set[str] | None = None,
    blocked: set[str] | None = None,
) -> list[SearchResult]:
    """丢弃主机名不在 `allowed` 中，或出现在 `blocked` 中的结果。"""
    keep: list[SearchResult] = []
    for r in items:
        host = urlparse(r.url).netloc.removeprefix("www.")
        if blocked and host in blocked:
            continue
        if allowed and host not in allowed:
            continue
        keep.append(r)
    return keep


financial_only = apply_domain_policy(
    mixed_results, allowed={"reuters.com", "wsj.com", "ft.com", "bloomberg.com"}
)
no_social = apply_domain_policy(mixed_results, blocked={"reddit.com", "twitter.com"})

pl.DataFrame(
    {
        "policy": ["raw retrieval", "allowlist (financial)", "blocklist (social)"],
        "n_results": [len(mixed_results), len(financial_only), len(no_social)],
        "hosts_kept": [
            ", ".join(urlparse(r.url).netloc for r in mixed_results),
            ", ".join(urlparse(r.url).netloc for r in financial_only),
            ", ".join(urlparse(r.url).netloc for r in no_social),
        ],
    }
)

# %% [markdown]
# <a id="tool-schema-translation"></a>
#
# ## 工具模式转换
#
# `ToolDefinition` 类会将搜索工具模式转换为 Anthropic 和 OpenAI 两种格式。LLM 据此了解有哪些
# 工具可用，以及如何调用它们。同一个定义可以适配不同提供方格式。

# %%
print(f"Tool: {SEARCH_TOOL.name}")
print(f"Description: {SEARCH_TOOL.description}")
print(f"Parameters: {json.dumps(SEARCH_TOOL.parameters, indent=2)}")
print(f"Required: {SEARCH_TOOL.required}")

# %% [markdown]
# <a id="anthropic-format"></a>
#
# ### Anthropic 格式
#
# Anthropic 在顶层使用 `input_schema`。

# %%
print(json.dumps(SEARCH_TOOL.to_anthropic_schema(), indent=2))

# %% [markdown]
# <a id="openai-format"></a>
#
# ### OpenAI 格式
#
# OpenAI 会将模式包装在 `function` 对象中，并使用 `type: "function"` 外层结构。

# %%
print(json.dumps(SEARCH_TOOL.to_openai_schema(), indent=2))

# %% [markdown]
# **观察**：结构差异很小（Anthropic 使用 `input_schema`，OpenAI 将其包装在 `function` 对象中）。
# 与提供方无关的工具定义可以避免模式与特定提供方不匹配。

# %% [markdown]
# <a id="when-the-tool-is-unavailable"></a>
#
# ## 工具不可用时
#
# 在无法访问外网的网络中部署智能体，或在提供方停机时运行智能体，系统仍需要有明确行为。
# `ToolExecutor` 会将客户端缺失视为一种已记录的结果，而不是异常：调用状态会记录为 `disabled`，
# 并返回空结果，因此智能体循环可以继续，记录也会说明证据为何缺失。若在这里抛出异常，运行就会
# 中止，也不会留下可审计记录。

# %%
disabled_executor = ToolExecutor(search=None)
empty = disabled_executor.execute_search("test query")
print(f"Results when disabled: {len(empty)}")
print(f"Log entry: {disabled_executor.execution_log[0].status}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **工具契约决定智能体能够知道什么。** 下游的一切内容，包括预测，都取决于搜索返回了什么，
#    因此工具契约值得投入与提示词同等的设计精力。
# 2. **发布日期筛选决定这是回测还是演示。** 没有该筛选时，对已解决问题进行评估的智能体会读到答案。
# 3. **没有日期的结果不等于截止日期前的结果。** 应在记录中将两者区分，并明确制定策略；若默默
#    将无日期证据视为满足时点要求，就会导致“没有使用事后信息”的主张失效。
# 4. **应在工具层执行来源政策，而非只写进提示词。** 模型有时不会遵守不读取社交媒体的要求；
#    但如果社交媒体来源永远无法到达模型，就不会发生这种情况。
# 5. **执行日志记录的是实际运行情况**，并与模型对自身行为的描述分开。当两者不一致时，应相信日志。
# 6. **一个工具定义，按提供方转换格式。** Anthropic 和 OpenAI 之间的模式差异只是机械性的；
#    使用单一 `ToolDefinition` 可避免两个事实来源逐渐偏离。
#
# **当前实现的已知局限。** 来源政策在检索后执行，因此被阻止的文档已经下载并产生费用；如果 API
# 提供提供方侧域名筛选，使用它会更省。允许列表只是一组发布方，是证据质量的粗略代理：同一篇
# 通讯社稿件即使分别出现在允许域名和阻止域名下，仍然是同一份证据。此处不会对重复结果去重，
# 因此智能体可能把同一报道的五个副本误认为五项独立佐证。
#
# **下一步**：[`03_state_and_memory`](03_state_and_memory.ipynb) 将明确智能体状态，使运行可以保存
# 检查点、重放，并根据证据质量设置门槛。
#
# **书中对应内容**：第 24.4 节讨论工具契约设计、Model Context Protocol 和沙箱模式。
