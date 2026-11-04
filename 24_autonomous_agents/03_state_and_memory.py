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
# <a id="agent-state-memory-and-quality-gates"></a>
#
# # 智能体状态、记忆与质量门槛
#
# **Docker 镜像**：`ml4t`
#
# [`01_react_reasoning`](01_react_reasoning.ipynb) 中的智能体将其掌握的所有信息都保存在消息历史中。
# 这足以生成答案，却不足以为答案辩护：对话结束后，没有记录说明考虑了哪些证据，无法从出错处重新
# 运行分析，也只能通过阅读两份转录文本来比较两次运行。本 Notebook 用智能体写入的类型化记录取代
# 转录文本，添加检查以阻止证据不足的运行给出自信答案，并展示有了这份记录后可以实现什么。
#
# **学习目标**：
# - 将研究运行所依赖的状态写入类型化记录，并与模型可见内容分开。
# - 当证据过少、过时或日期晚于问题截止日期时拒绝作答，并记录是哪项检查拒绝了该运行。
# - 在运行过程中将状态保存为 JSON 并恢复，使运行可以继续，而不必从头开始。
# - 移除一类证据后重新运行已保存的状态，以判断这类证据是否实际发挥了作用。
#
# **书中对应内容**：第 24 章第 24.3 节（智能体记忆：状态、持久化和重放）
#
# **前置条件**：[`01_react_reasoning`](01_react_reasoning.ipynb)（提供方）、
# [`02_tool_contracts`](02_tool_contracts.ipynb)（工具）。

# %%
"""智能体状态、记忆与质量门槛：明确且可检查的运行状态。"""

import json
from datetime import date, datetime, timedelta

from agent_fixtures import get_demo_question
from agent_schemas import (
    AgentState,
    check_consistency_gate,
    check_coverage_gate,
    check_freshness_gate,
    run_quality_gates,
)

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `AS_OF_ISO` 是此次运行假定发生的时刻。所有依赖时间的判断都以它为准，而不是看当前时钟，因此
# 本 Notebook 今天和明年运行都会产生相同输出。它被设为演示问题 2025-02-20 截止日期的前一天，
# 因而这次运行处于回答该问题的预测者当时所处的位置。
#
# `RUN_ID` 用于标识运行。只有能够与其他运行区分开来，检查点才有意义；这里使用固定值以保持打印
# 输出稳定。真实部署会为每次运行生成一个标识；若未提供，`AgentState` 就会这样处理。

# %% tags=["parameters"]
AS_OF_ISO = "2025-02-19T12:00:00"
RUN_ID = "ch24-state-demo"

# %%
as_of = datetime.fromisoformat(AS_OF_ISO)

# %% [markdown]
# <a id="why-a-trace-is-not-state"></a>
#
# ## 为什么轨迹不等于状态
#
# [`01_react_reasoning`](01_react_reasoning.ipynb) 已会写入持久记录：`RunTrace` 将问题、每条提示词
# 和回复、以及每项搜索结果保存到 JSON 文件，重放路径会重新读取该文件。因此运行可复现，读者也
# 能确切查看发生了什么。
#
# 但这份记录无法参与运行本身。它是在结束时从外部写入的，保存的是模型对话，而不是智能体自身的
# 结论。研究流程所需的以下四项仍然缺失：
#
# - **存放派生知识的位置。** 智能体判定相关的证据、尚未解决的问题以及目前作出的决定，都不属于
#   提示词或回复。
# - **回答前的检查对象。** 门槛必须读取证据的结构化记录，而非转录文本，并且必须在智能体仍能
#   据此采取行动时运行。
# - **恢复点。** 对话日志可以重放一次运行，但无法在更改设置后从中途继续。
# - **可比较的对象。** 两次运行就是两段对话，比较散文文本差异不能算作测量；两个 `AgentState`
#   记录可以逐字段比较。
#
# 因此，轨迹和状态是用途不同的产物，本章会同时保留两者：`RunTrace` 记录从外部观察到的运行过程，
# `AgentState` 记录智能体内部掌握的信息。

# %% [markdown]
# <a id="the-agentstate-schema"></a>
#
# ## AgentState 模式
#
# `agent_schemas.py` 中的 `AgentState` 包含八个字段，分为四组：
#
# - **身份**：`run_id`、`question`、`cutoff_date`——标识这次运行、它要回答的问题，以及证据允许
#   发布的最晚日期。
# - **证据**：`evidence` 保存收集到的文档，`open_questions` 保存智能体尚未解决的问题。
# - **来源追溯**：`tool_trace` 记录运行中的每次工具调用，包括未返回任何结果的调用。
# - **检查**：`quality_gates` 保存下方定义的检查及其结果；`synthesis_status` 从 `pending` 经
#   `in_progress` 转为 `complete`，若门槛拒绝该运行则转为 `abstained`。
#
# 它是一个简单的数据类，包含 `to_json` 和 `from_json`；检查点只需要这些功能。

# %%
question = get_demo_question()
state = AgentState(
    question=question.question,
    cutoff_date=question.cutoff_date,
    run_id=RUN_ID,
)
print(f"Run ID:         {state.run_id}")
print(f"Question:       {state.question}")
print(f"Cutoff:         {state.cutoff_date}")
print(f"Status:         {state.synthesis_status}")
print(f"Evidence items: {len(state.evidence)}")
print(f"Quality gates:  {len(state.quality_gates)}")
# %% [markdown]
# <a id="collecting-evidence"></a>
#
# ## 收集证据
#
# 智能体每次搜索都会追加两条记录：一条证据项，保存返回内容；一条工具轨迹项，记录调用确实发生过。
# 两者都要保留，因为没有返回结果的搜索不会改变证据列表，却会使轨迹多出一项；只有轨迹才能区分
# “智能体没有查找”和“智能体查找了但一无所获”。
#
# 证据项包含 `type`、生成它的 `source`、检索时的 `timestamp`、对应的 `query`，以及 `content`
# 内容本身。下方三项代表一个简短研究会话，并逐项写出以展示各自结构；真实运行时，它们来自
# [`02_tool_contracts`](02_tool_contracts.ipynb) 中的搜索客户端。

# %% [markdown]
# 第一项是直接针对问题的搜索：目前关于所预测事件有哪些说法。

# %%
search_evidence: list[dict] = []

search_evidence.append(
    {
        "type": "search_results",
        "source": "web_search",
        "timestamp": as_of.isoformat(),
        "query": "NVIDIA Q4 FY2025 earnings expectations",
        "content": {
            "results": [
                {
                    "title": "NVIDIA suppliers signal continued AI server demand",
                    "url": "https://wsj.com/nvidia-supply-chain",
                    "snippet": "Supply-chain checks point to resilient GPU demand ahead of earnings report.",
                    "published": "2025-02-17",
                },
                {
                    "title": "Analysts raise NVIDIA targets ahead of earnings",
                    "url": "https://nasdaq.com/nvidia-targets",
                    "snippet": "Street revisions remain constructive ahead of the Feb 26 report.",
                    "published": "2025-02-18",
                },
            ]
        },
    }
)

# %% [markdown]
# 第二项针对决定结果的业务线进行更具体的查询。它仍使用相同的 `search_results` 类型：类型表示
# 证据的种类，而非生成它的查询。

# %%
search_evidence.append(
    {
        "type": "search_results",
        "source": "web_search",
        "timestamp": as_of.isoformat(),
        "query": "NVIDIA data center revenue growth",
        "content": {
            "results": [
                {
                    "title": "Data center revenue expected to exceed $30B",
                    "url": "https://reuters.com/nvidia-data-center",
                    "snippet": "Consensus estimates point to another record quarter for data center.",
                    "published": "2025-02-15",
                },
            ]
        },
    }
)

# %% [markdown]
# 第三项是**基准率**：不考虑本季度的具体情况，该事件过去发生的频率。它被单独标记类型，因为下方
# 覆盖度门槛要求必须包含这一类证据，原因值得明确说明。若只根据当前报道进行预测，模型会沿着眼前的
# 叙述推理并忽略发生频率；概率应以历史基准为起点再进行调整。

# %%
search_evidence.append(
    {
        "type": "base_rate",
        "source": "web_search",
        "timestamp": as_of.isoformat(),
        "query": "NVIDIA historical earnings beat rate",
        "content": {
            "results": [
                {
                    "title": "NVIDIA has beaten earnings estimates 8 of last 8 quarters",
                    "url": "https://nasdaq.com/nvidia-earnings-history",
                    "snippet": "Strong track record of exceeding consensus, with average surprise of 12%.",
                    "published": "2025-02-10",
                },
            ]
        },
    }
)

# %% [markdown]
# 将这些项目追加到状态中，会使每项证据都与其轨迹记录对应起来。

# %%
for item in search_evidence:
    state.evidence.append(item)
    state.tool_trace.append({"tool": "search", "query": item["query"], "status": "success"})

print(f"Evidence collected: {len(state.evidence)} items")
print(f"Search calls made: {len(state.tool_trace)}")
for item in state.evidence:
    n_results = len(item["content"].get("results", []))
    print(f'  [{item["type"]}] "{item["query"][:45]}" -> {n_results} results')
# %% [markdown]
# <a id="quality-gates"></a>
#
# ## 质量门槛
#
# **质量门槛**是在允许智能体生成答案前，对状态执行的检查。它是关于证据的契约：用代码说明一次
# 运行必须收集到什么程度，输出才值得阅读。门槛失败时，智能体会继续收集信息或弃答，并记录失败；
# 这样，证据不足的运行就会明确显示不足，而不会悄悄表现得信心十足。
#
# 三个门槛分别覆盖证据不足的三种情况：
#
# 1. **覆盖度**检查证据数量是否足够，以及是否包含所需类型。
# 2. **新鲜度**检查智能体距离上次查找过去了多久。
# 3. **一致性**检查它读取的内容是否有任何一项在截止日期之后发布。

# %% [markdown]
# <a id="coverage-gate"></a>
#
# ### 覆盖度门槛
#
# 该门槛包含两个条件。所需类型规定了预测需要*哪类*证据：`search_results` 说明当前情况，
# `base_rate` 说明事件过去发生的频率。只获得当前报道时，模型可能顺着叙述推理并忽略发生频率，
# 这就是典型的基准率忽视；要求两种类型都存在，是一种成本较低的结构性防护。`min_items` 则回答
# 数量需要多少：本章将三条记录作为实际最低要求，既足以让常规运行通过，又能防止一次搜索就满足条件。


# %% [markdown]
# <a id="freshness-gate"></a>
#
# ### 新鲜度门槛
#
# 此门槛读取每项证据的 `timestamp`，即智能体检索文档的时间，而不是文档的发布日期。两者在两个
# 方向上都可能不同：一小时前检索 2019 年论文的运行是新鲜的；三天前检索今晨报道的运行则不是。
# 默认窗口为 24 小时，因为本章问题会随新闻周期解决；若问题涉及季度申报，则需要更宽的窗口。
#
# 未来时间戳会被视为失败，而非最具新鲜度。这意味着时钟、夹具或检查点有误；若门槛将其判为新鲜，
# 就会在记录不可信时让运行通过。


# %% [markdown]
# <a id="consistency-gate"></a>
#
# ### 一致性门槛
#
# 新鲜度针对运行本身；一致性针对文档。每条搜索结果都必须带有可解析且早于问题截止日期的发布日期。
# 结果可能以三种方式失败，我们会分别报告，因为它们的含义不同：缺少日期表示工具无法确定日期；
# 日期无法解析表示提供方存在错误；日期晚于截止日期则说明事后信息已经进入运行。
#
# [`02_tool_contracts`](02_tool_contracts.ipynb) 会在检索时进行筛选，因此常规运行中不会有内容到达此处
# 并触发失败。这个门槛在流水线另一端对同一属性进行第二次检查，因为第一次检查可能被绕过：证据可能
# 来自夹具、检查点，或来自编写时间晚于该筛选器的工具。

# %% [markdown]
# 这三个函数与 `AgentState` 一同定义在 `agent_schemas.py` 中，因此
# [`04_research_agent`](04_research_agent.ipynb) 会使用此处演示的确切定义检查证据。截止日期和
# 每项结果日期由同一个解析器处理，因此截止比较接受的日期不会被结果比较拒绝；每个门槛都会收集
# 所有失败项而不是遇到第一项就停止，所以一次运行可以报告问题的完整范围。

# %% [markdown]
# <a id="running-the-gates"></a>
#
# ### 运行门槛
#
# `run_quality_gates` 会运行这三项检查、将结果保存在状态中并返回结果，因此检查点不仅包含证据，
# 也包含对证据的判断。失败后如何处理由调用方决定，而非门槛本身决定：
# [`04_research_agent`](04_research_agent.ipynb) 会在智能体运行结束后执行相同的三项检查，并报告结果。

# %%
gates = run_quality_gates(state, as_of=as_of)

print("Quality gate results:")
for g in gates:
    status = "PASS" if g.passed else "FAIL"
    print(f"  [{status}] {g.gate_name}: {g.reason}")

all_passed = all(g.passed for g in gates)
print(f"\nAll gates passed: {all_passed}")

# %% [markdown]
# 三项检查全部通过。此次运行通过三条记录收集了两种必需证据类型，在声明的时点检索了这些证据，
# 且读取的所有文档都在截止日期之前发布。通过门槛只说明证据可以接受，仅此而已：这些检查都没有
# 阅读文档实际声称了什么。

# %% [markdown]
# <a id="what-each-gate-catches"></a>
#
# ## 各项门槛能发现什么
#
# 如果从未见过某项门槛失败，就不应信任它。下方每种状态都只违反一项契约，因此可以将失败归因于
# 触发它的检查，而不是靠猜测判断。

# %% [markdown]
# <a id="too-few-evidence-types"></a>
#
# ### 证据类型不足
#
# 只有一次搜索和一项结果，没有历史基准。覆盖度门槛先检查所需类型，再检查数量，因此这里会报告
# 缺少一种证据类型。

# %%
sparse_state = AgentState(question="one search only", cutoff_date="2025-02-20")
sparse_state.evidence.append(
    {
        "type": "search_results",
        "source": "web_search",
        "timestamp": as_of.isoformat(),
        "query": "NVIDIA Q4 FY2025 earnings expectations",
        "content": {"results": [{"title": "Single result", "published": "2025-02-15"}]},
    }
)

sparse_gates = run_quality_gates(sparse_state, as_of=as_of)
print("Gates on the one-search state:")
for g in sparse_gates:
    print(f"  [{'PASS' if g.passed else 'FAIL'}] {g.gate_name}: {g.reason}")

# %% [markdown]
# <a id="both-types-too-little-of-either"></a>
#
# ### 两种类型齐全，但数量都不足
#
# 覆盖度包含两个条件，而非一个。该状态满足类型要求，但仍会失败，因为两条记录低于门槛设定的最小值。

# %%
thin_state = AgentState(question="both types, two records", cutoff_date="2025-02-20")
thin_state.evidence.extend(
    [
        {
            "type": "search_results",
            "source": "web_search",
            "timestamp": as_of.isoformat(),
            "query": "NVIDIA Q4 FY2025 earnings expectations",
            "content": {"results": [{"title": "Supply chain check", "published": "2025-02-17"}]},
        },
        {
            "type": "base_rate",
            "source": "web_search",
            "timestamp": as_of.isoformat(),
            "query": "NVIDIA historical earnings beat rate",
            "content": {"results": [{"title": "Beat history", "published": "2025-02-10"}]},
        },
    ]
)

thin_gates = run_quality_gates(thin_state, as_of=as_of)
print("Gates on the two-record state:")
for g in thin_gates:
    print(f"  [{'PASS' if g.passed else 'FAIL'}] {g.gate_name}: {g.reason}")

# %% [markdown]
# <a id="a-document-published-after-the-cutoff"></a>
#
# ### 文档在截止日期后发布
#
# 这是最重要但最少出现的失败。该状态包含足够的两类证据，检索时间也符合要求；但其中一条搜索
# 结果发布于 2025-02-27，也就是 NVIDIA 公布业绩的次日。读取该结果的智能体不是在做预测，但它的
# 预测看起来会非常出色。

# %%
bad_state = AgentState(question="reads past the cutoff", cutoff_date="2025-02-20")
bad_state.evidence.extend(
    [
        {
            "type": "search_results",
            "source": "web_search",
            "timestamp": as_of.isoformat(),
            "query": "NVIDIA Q4 FY2025 earnings expectations",
            "content": {
                "results": [
                    {"title": "Pre-cutoff article", "published": "2025-02-18"},
                    {"title": "Earnings beat confirmed", "published": "2025-02-27"},
                ]
            },
        },
        {
            "type": "search_results",
            "source": "web_search",
            "timestamp": as_of.isoformat(),
            "query": "NVIDIA data center revenue growth",
            "content": {"results": [{"title": "Data center outlook", "published": "2025-02-15"}]},
        },
        {
            "type": "base_rate",
            "source": "web_search",
            "timestamp": as_of.isoformat(),
            "query": "NVIDIA historical earnings beat rate",
            "content": {"results": [{"title": "Base rate data", "published": "2025-02-10"}]},
        },
    ]
)

bad_gates = run_quality_gates(bad_state, as_of=as_of)
print("Gates on the state that read past its cutoff:")
for g in bad_gates:
    print(f"  [{'PASS' if g.passed else 'FAIL'}] {g.gate_name}: {g.reason}")
    for issue in g.details.get("issues", []) if not g.passed else []:
        print(f"    -> {issue}")

# %% [markdown]
# <a id="stale-evidence"></a>
#
# ### 证据过时
#
# 新鲜度与一致性回答不同的问题。一致性检查文档是否在截止日期前发布；新鲜度检查智能体多久之前
# 进行过检索。若某次运行两天前收集证据、现在才生成预测，它读取的就是过时的世界快照，无论文档
# 发布日期是什么。
#
# 下方状态包含两种必需类型，所有文档的日期都远早于截止日期，因此覆盖度和一致性检查会通过。它的
# 检索时间戳比声明的时点早 48 小时，超过门槛默认的 24 小时窗口。

# %%
stale_ts = (as_of - timedelta(hours=48)).isoformat()
stale_state = AgentState(question="gathered two days ago", cutoff_date="2025-02-20")
stale_state.evidence.extend(
    [
        {
            "type": "search_results",
            "source": "web_search",
            "timestamp": stale_ts,
            "query": "NVIDIA earnings (stale)",
            "content": {"results": [{"title": "Old article", "published": "2025-02-12"}]},
        },
        {
            "type": "base_rate",
            "source": "web_search",
            "timestamp": stale_ts,
            "query": "NVIDIA beat rate (stale)",
            "content": {"results": [{"title": "Historical beats", "published": "2025-02-10"}]},
        },
        {
            "type": "search_results",
            "source": "web_search",
            "timestamp": stale_ts,
            "query": "NVIDIA guidance (stale)",
            "content": {"results": [{"title": "Guidance recap", "published": "2025-02-11"}]},
        },
    ]
)
stale_gates = run_quality_gates(stale_state, as_of=as_of)
print("Stale state gates:")
for g in stale_gates:
    status = "PASS" if g.passed else "FAIL"
    print(f"  [{status}] {g.gate_name}: {g.reason}")

# %% [markdown]
# <a id="checkpointing"></a>
#
# ## 检查点
#
# `AgentState` 是由普通列表和字符串组成的数据类，因此可以用 `json.dumps(asdict(self))` 序列化，
# 并通过构造函数恢复。简单正是其优点：如果检查点格式需要自定义编码器，有人新增字段时就可能被
# 静默遗漏。
#
# 该记录使用 JSON 而非 pickle，原因与它需要存放在上下文窗口之外相同。要读取 pickle，必须使用
# 此版本的代码库；JSON 检查点则可以用文本编辑器打开、与其他运行比较、无需加载 Python 就能查询，
# 五年后也可由完全不了解 `AgentState` 的程序读取。

# %%
checkpoint = state.to_json()
print(f"Checkpoint size: {len(checkpoint):,} bytes")

data = json.loads(checkpoint)
print(f"Top-level fields: {list(data.keys())}")
print(f"Evidence items:   {len(data['evidence'])}")
print(f"Quality gates:    {len(data['quality_gates'])}")

# %% [markdown]
# 恢复后必须得到同一份记录，而不仅是相似记录。比较两种序列化形式可以一次检查所有字段，也包括
# 手动比较时可能漏看的字段。

# %%
restored = AgentState.from_json(checkpoint)
print(f"Restored run ID:   {restored.run_id}")
print(f"Restored evidence: {len(restored.evidence)} items")
print(f"Restored gates:    {len(restored.quality_gates)} results")

assert restored.to_json() == checkpoint, "checkpoint did not survive the round trip"
print("Round trip: byte-identical")

# %% [markdown]
# <a id="replay-what-happens-without-the-historical-anchor"></a>
#
# ## 重放：缺少历史基准时会发生什么
#
# 保存检查点不只是为了继续运行。已保存的状态也可以作为实验输入：恢复状态、更改一项内容、重新运行
# 门槛，然后查看哪些结果发生变化。下方要检验的问题是，基准率证据究竟发挥了关键作用，还是仅作装饰。

# %%
print("=== Original run ===")
for g in state.quality_gates:
    print(f"  [{('PASS' if g.passed else 'FAIL')}] {g.gate_name}")

ablation = AgentState.from_json(checkpoint)
ablation.evidence = [e for e in ablation.evidence if e["type"] != "base_rate"]
ablation_gates = run_quality_gates(ablation, as_of=as_of)

print("\n=== Without base-rate evidence ===")
print(f"Evidence items: {len(ablation.evidence)} (was {len(state.evidence)})")
for g in ablation_gates:
    print(f"  [{('PASS' if g.passed else 'FAIL')}] {g.gate_name}")

# %%
if not all(g.passed for g in ablation_gates):
    ablation.synthesis_status = "abstained"
    print(f"Synthesis status: {ablation.synthesis_status}")
    print("No forecast is produced: the coverage contract is not satisfied.")
else:
    print("All gates still pass; the base rate was not required for coverage.")

# %% [markdown]
# 移除基准率后，证据类型不再满足覆盖度门槛要求，因此运行选择弃答。值得讨论的是这一行为，而非代码
# 本身：是否应因缺少历史频率而拒绝预测，是一项研究决策；将其写成门槛，才使这项决策明确可查，而
# 不是智能体碰巧搜索了什么所导致的意外结果。

# %% [markdown]
# <a id="where-this-sits-in-the-memory-hierarchy"></a>
#
# ## 它在记忆层级中的位置
#
# 通常会区分三类记忆，但由于语言模型会将它们全部作为同一提示词中的文本呈现，所以很容易混为一谈。
# **工作记忆**是上下文窗口：模型本轮可以看到的内容，由
# [`01_react_reasoning`](01_react_reasoning.ipynb) 构建。**短期记忆**是此次运行自身的持久记录，
# 即上方的 `AgentState`：它在对话结束后仍然存在，也可由模型之外的程序读取。**长期记忆**是跨运行
# 保存的知识，按需检索，而不是一直放在提示词中；第 22 章通过检索增强生成构建了这种记忆。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **可供审计的智能体状态必须存放在上下文窗口之外。** 消息历史是转录文本，不是记录：它无法
#    查询、比较或重放，而且会在对话结束时消失。
# 2. **门槛是关于证据的契约，并在综合分析前检查。** 它用代码明确规定一次运行必须收集到什么程度
#    才能生成答案，因此证据不足的运行会弃答，而不是自信猜测。
# 3. **区分证据检索时间和发布时间。** 它们回答不同问题——运行是否过时，以及运行是否读取了未来
#    信息；将二者混为一谈会让一个问题掩盖另一个问题。
# 4. **弃答是一种结果，而非失败。** 缺乏证据支持的预测比没有预测代价更高，因为它会像有判断依据
#    一样被评分。
# 5. **检查点让消融实验变成一行操作。** 恢复状态、移除一类证据、重新运行门槛，然后查看变化。
#
# **当前实现的已知局限。** 门槛会检查证据是否存在、是否新鲜、是否早于截止日期；但都不会评估证据
# 质量、五条结果究竟来自五个来源还是同一篇通讯社报道的五个副本，也不会判断来源之间是否互相矛盾。
# 新鲜度依据声明的时点，而不是系统时钟；这使重放成为可能，也意味着过时运行在重放时会被视为新鲜。
# 此外，门槛只在综合分析前运行一次，因此综合期间到达的证据不受门槛检查。
#
# **下一步**：[`04_research_agent`](04_research_agent.ipynb) 将提供方、搜索工具和此状态组合为一个
# 智能体，由它收集证据、运行这些门槛，并选择预测或弃答。
#
# **书中对应内容**：第 24.3 节深入讨论记忆层级，包括向量存储和由 RAG 支持的长期记忆。
