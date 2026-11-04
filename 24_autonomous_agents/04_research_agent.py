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
# <a id="the-research-agent"></a>
#
# # 研究智能体
#
# **Docker 镜像**：`ml4t`
#
# 前三个 Notebook 分别构建了各个组件：模型客户端、带截止日期和来源政策的搜索工具，以及带质量门槛
# 的状态记录。本 Notebook 将它们组装为一个对象，接收问题并返回概率及其所有依据；本章后续每个
# Notebook 都会以此为基本单元。
#
# **学习目标**：
# - 将模型客户端、搜索工具和轮次预算组合成一个智能体，使其端到端回答问题。
# - 解析并验证被代码围栏包围、带前缀或格式错误的模型回复；将其交回模型修正，而不是直接失败。
# - 通过代码从预测中推导置信度、情绪、证据类别和关键发现，确保每个智能体的元数据生成方式一致。
# - 区分已给出概率的智能体和耗尽轮次的智能体，并在求均值时排除后者。
# - 阅读已保存的运行记录，无需 API 调用即可复现数月前作出的预测。
#
# **书中对应内容**：第 24 章第 24.6 节（设计流水线核心研究智能体）
#
# **前置条件**：[`01_react_reasoning`](01_react_reasoning.ipynb)（提供方）、
# [`02_tool_contracts`](02_tool_contracts.ipynb)（工具）、
# [`03_state_and_memory`](03_state_and_memory.ipynb)（状态和门槛）。

# %%
"""研究智能体：包含丰富输出提取的 ReAct 循环。"""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import json
import re
from datetime import date

import polars as pl
from agent_fixtures import get_chapter_contested_question
from agent_observability import (
    TRACES_DIR,
    RunTrace,
    merge_calls,
    show_agent_timeline,
    trace_llm,
)
from agent_pipeline import validate_probabilities
from agent_providers import ChatMessage, LLMClient, TokenUsage, create_llm_client
from agent_schemas import (
    AgentForecastArtifact,
    AgentTrace,
    EvidenceQuality,
    ForecastQuestion,
    SearchResult,
    Sentiment,
)
from agent_tools import (
    MockSearchClient,
    SearchClient,
    ToolExecutor,
    create_search_client,
    eligible_results,
    format_search_results,
)

# %% tags=["parameters"]
# 默认的 RUN_LIVE=False 会重放下方命名的 2026-06-09 固定轨迹：Notebook 重新加载已保存的运行记录，
# 不发起 API 调用，因此智能体输出稳定且与本章一致。若要实时预测当前问题，请将 RUN_LIVE 设为 True
# （并配置 API 密钥）；实时路径会生成不同的数值。
RUN_LIVE = False
PINNED_TRACE = "04_research_agent_20260609T141730Z_b694ab4d0453.json"

LLM_PROVIDER = ""  # 留空时读取 .env；设为 "mock" 时选择合成夹具
MAX_STEPS = 5
MAX_SEARCH_RESULTS = 5

# %% [markdown]
# <a id="prompt-templates"></a>
#
# ## 提示词模板
#
# 系统提示词固定了智能体角色和两项硬性约束：输出有效 JSON，不得查询市场本身的价格。第二项约束
# 对评估很重要。若智能体读取正在用于评分的预测市场价格，就只是抄答案，而且这种抄袭会得到高分；
# 因此，除了告知模型这项约束外，下方还会对照已保存的提示词进行验证，而不是只依赖模型遵守。

# %%
AGENT_SYSTEM_PROMPT = """\
You are a forecasting agent in a multi-agent forecasting system.

Your job:
1) Gather evidence by issuing web/news search queries when needed.
2) Then produce a binary probability forecast for the question.

You must follow the action schema exactly and output valid JSON only.
You must not browse prediction market prices unless they are explicitly provided.
Cite a retained source URL or title in your rationale. If evidence is insufficient,
return {"action":"abstain","rationale":"what is missing"}."""

# %% [markdown]
# <a id="step-prompt"></a>
#
# ### 步骤提示词
#
# 提供问题、可选的市场背景和动作模式。智能体每一步必须恰好输出一个 JSON 动作。


# %%
def build_step_prompt(
    question: ForecastQuestion,
    market_price: float | None = None,
    max_steps: int | None = None,
) -> str:
    """将问题上下文格式化为步骤提示词。

    提供 ``max_steps`` 时，会告知智能体搜索预算，并促使它在证据充分时作出预测——搜索并非免费；
    知道预算限制的智能体会停止反复改写同一查询，并给出预测。
    """
    prompt = f"QUESTION:\n{question.question}\n\n"
    if question.description:
        prompt += f"MARKET CONTEXT:\n{question.description}\n\n"
    if market_price is not None:
        prompt += f"MARKET IMPLIED PROBABILITY (p_yes):\n{market_price}\n\n"
    if max_steps is not None:
        prompt += (
            f"SEARCH BUDGET: you have at most {max_steps} steps. Search only when a "
            "specific, named fact is missing - do not reformulate a query you already "
            "ran. As soon as you have a base rate and the current signal, forecast.\n\n"
        )
    prompt += (
        "NEXT ACTION SCHEMA (output JSON only):\n"
        'If you need more info:\n{"action":"search","query":"..."}\n'
        "If you are ready to forecast:\n"
        '{"action":"forecast","p_yes":0.XX,"rationale":"short explanation '
        'grounded in evidence and base rates"}\n\n'
        "Pick exactly one action."
    )
    return prompt


# %% [markdown]
# <a id="json-parsing"></a>
#
# ## JSON 解析
#
# LLM 有时会用 Markdown 代码块包住 JSON，或在其后添加文本。稳健解析会先尝试 `json.loads`，
# 失败后再提取第一个 `{...}` 块。


# %%
def parse_json(raw: str) -> dict:
    """解析 LLM 输出中的 JSON，失败时回退到括号块提取。"""
    raw = raw.strip()
    try:
        parsed = json.loads(raw)
        return (
            parsed
            if isinstance(parsed, dict)
            else {"action": "invalid", "error": "Expected JSON object"}
        )
    except json.JSONDecodeError:
        pass

    # 移除 Markdown 代码围栏
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        parsed = json.loads(raw)
        return (
            parsed
            if isinstance(parsed, dict)
            else {"action": "invalid", "error": "Expected JSON object"}
        )
    except json.JSONDecodeError:
        pass

    # 提取第一个 {...} 块
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            return (
                parsed
                if isinstance(parsed, dict)
                else {"action": "invalid", "error": "Expected JSON object"}
            )
        except json.JSONDecodeError:
            pass

    return {"action": "invalid", "error": "JSON parse failure"}


# %% [markdown]
# <a id="rich-output-extraction"></a>
#
# ## 丰富输出提取
#
# 智能体生成预测后，我们会从 LLM 原始输出中提取额外元数据。这些字段会为 `AgentForecastArtifact`
# 补充置信度、情绪、关键发现、不确定性和证据质量。

# %% [markdown]
# <a id="confidence-extraction"></a>
#
# ### 置信度提取
#
# 若预测 JSON 包含 `confidence` 字段，则直接使用（截断到 $[0, 1]$）。否则根据概率的极端程度
# 推算置信度：$\text{confidence} = 2 \cdot |p_{\text{yes}} - 0.5|$。


# %%
def extract_confidence(action: dict) -> float:
    """从动作字典中提取置信度，或根据概率推算。"""
    if "confidence" in action:
        try:
            return max(0.0, min(1.0, float(action["confidence"])))
        except (TypeError, ValueError):
            pass
    p = float(action.get("p_yes", 0.5))
    return round(abs(p - 0.5) * 2, 3)


# %% [markdown]
# <a id="parsing-and-validating-the-models-reply"></a>
#
# ## 解析并验证模型回复
#
# 被要求输出 JSON 的模型大多数时候会照做。其他情况下，它可能用 Markdown 围栏包住对象、在对象
# 前添加一句说明，或返回格式正确但并非有效动作的内容。这三种情况都很常见，也都不应算作错误；
# 若智能体因此崩溃，就无法无人值守运行。
#
# `parse_json` 接受恰好一个 JSON 对象，可以带围栏，也可以不带；其他内容都会转换为明确的解析失败
# 动作。随后 `validate_action` 会根据两种已说明的模式检查对象：搜索动作需要非空字符串查询；预测
# 动作需要有限数值 `p_yes` 和字符串理由。任何组件使用概率前都会将其截断到 $[0, 1]$。任一检查
# 未通过的回复都会耗费一个轮次，并交回模型修正。
#
# 这两个函数都来自 `agent_research.py`，而非在此另行编写，因为本章每个智能体都必须以相同方式
# 拒绝相同的格式。若不同 Notebook 使用不同解析器，就会产生看似判断不同、实则解析规则不同的分歧。


# %% [markdown]
# <a id="derived-fields"></a>
#
# ## 派生字段
#
# 模型会返回概率和理由。产物中的其他内容都由下方函数根据这两项计算得出。将派生逻辑保留在代码中，
# 而不是要求模型生成，可确保每个智能体的元数据算法一致，从而使智能体可比较；这也意味着字段质量
# 取决于其定义，而这里有意采用了若干粗略定义。打印时会将它们标注为启发式指标。

# %% [markdown]
# <a id="confidence"></a>
#
# ### 置信度
#
# 若模型主动提供 `confidence` 字段，则使用该值并截断到 $[0, 1]$。否则，置信度按概率与五五开的
# 距离计算：$\text{confidence} = 2\,\lvert p_{\text{yes}} - \tfrac{1}{2} \rvert$。五五开时
# 置信度为零，确定性为 1 或 0 时置信度为一。
#
# 该值描述概率的位置，而非其背后的证据。一位智能体阅读了四十份文档并判断问题确实五五开，其
# 置信度为零；另一位什么都没读、直接猜五五开的智能体也同样为零。这个数值计算成本低，且对所有
# 智能体含义相同，这就是它的用途。若要回答模型是否可靠，则需要检查校准情况：声称概率为 70% 的
# 事件是否约有 70% 的时间发生。
# [`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb) 会构建这套计算，并使用
# 合成输入运行；要真实测量，需要在问题解决之前记录预测，而本章的捕获记录中没有这样的数据。


# %% [markdown]
# <a id="sentiment-extraction"></a>
#
# ### 情绪提取
#
# 将 $p_{\text{yes}}$ 机械映射到五级情绪尺度。


# %%
def extract_sentiment(p_yes: float) -> Sentiment:
    """根据概率推断情绪。"""
    if p_yes > 0.8:
        return Sentiment.STRONGLY_BULLISH
    if p_yes > 0.6:
        return Sentiment.BULLISH
    if p_yes > 0.4:
        return Sentiment.NEUTRAL
    if p_yes > 0.2:
        return Sentiment.BEARISH
    return Sentiment.STRONGLY_BEARISH


# %% [markdown]
# <a id="key-findings"></a>
#
# ### 关键发现
#
# 要求模型简短说明理由时，它通常会列举依据，但格式由模型自行选择：有时每行以破折号或数字开头，
# 有时会在句子中连写成 `(1) ... (2) ...`。此函数兼容两种格式：若存在行首列表项则优先使用，否则
# 回退到行内标记；同时要求至少有两个标记，避免将普通文本中的单个括号数字误认为列表。
#
# 理由中没有列举内容时，此字段就返回空结果；这是真实反映，而非失败：该字段记录模型如何呈现理由，
# 而不是模型实际有多少理由。
#
# 最后一项行内内容需要特别处理，因为最后一个标记之后的文本会一直延伸到模型后续内容，因此必须在
# 该项自身的句子边界处截断。确定边界时需要区分句号和缩写：*U.S. inflation remains elevated* 是
# 一个句子，若每遇句点都截断，就只会返回 `U.S`。只有句点前的字母不是大写、且后一个词以大写字母
# 开头时，才视为该项结束。


# %%
def extract_key_findings(rationale: str) -> list[str]:
    """从理由中提取项目符号条目和编号条目。"""
    findings = []
    for line in rationale.split("\n"):
        line = line.strip()
        if re.match(r"^[-•*]\s+", line):
            findings.append(re.sub(r"^[-•*]\s+", "", line).strip())
        elif re.match(r"^\d+[.)]\s+", line):
            findings.append(re.sub(r"^\d+[.)]\s+", "", line).strip())
    return findings[:10]


# %% [markdown]
# <a id="uncertainty-extraction"></a>
#
# ### 不确定性提取
#
# 识别理由中包含不确定性表述的句子。


# %%
def extract_uncertainties(rationale: str) -> list[str]:
    """识别提及不确定性的句子。"""
    uncertainty_words = {
        "uncertain",
        "unclear",
        "unknown",
        "risk",
        "caveat",
        "however",
        "but",
        "although",
    }
    sentences = re.split(r"[.!?]+", rationale)
    return [
        s.strip() for s in sentences if s.strip() and any(w in s.lower() for w in uncertainty_words)
    ][:5]


# %% [markdown]
# <a id="evidence-quality-assessment"></a>
#
# ### 证据质量评估
#
# 此处的数量启发式只使用查询数和结果数，不验证来源可信度、独立性或时点可用性。


# %%
def assess_evidence_quality(sources_consulted: int, queries_made: int) -> EvidenceQuality:
    """根据搜索指标评估证据质量。"""
    if sources_consulted >= 10 and queries_made >= 3:
        return EvidenceQuality.HIGH
    if sources_consulted >= 5 or queries_made >= 2:
        return EvidenceQuality.MEDIUM
    return EvidenceQuality.LOW


# %% [markdown]
# <a id="react-step-handlers"></a>
#
# ## ReAct 步骤处理器
#
# ReAct 循环每一步会处理三种动作之一：搜索、预测或无法识别的动作。将每个分支提取为小型自由函数，
# 可以让智能体类专注于迭代和组装。


# %%
# 检查返回的来源，包括提供的上下文。


# %% [markdown]
# <a id="the-researchagent-class"></a>
#
# ## ResearchAgent 类
#
# 智能体持有 LLM、搜索执行器和迭代预算。其 `run()` 方法执行 ReAct 循环，将每一步分派给上方的
# 处理器，并返回包含累计元数据的 `AgentForecastArtifact`。NB06（多智能体）和 NB08（完整流水线）
# 会直接复用此类。


# %%
class ResearchAgent:
    """生成带证据引用概率预测的 ReAct 研究智能体。

    实现与 AIA Forecaster 研究智能体相同的循环：搜索证据，再生成包含丰富元数据的预测。
    """

    def __init__(
        self,
        llm: LLMClient,
        search: SearchClient | None = None,
        agent_id: str = "agent_0",
        max_steps: int = 6,
        max_search_results: int = 5,
    ) -> None:
        self.llm = llm
        self.executor = ToolExecutor(search=search)
        self.agent_id = agent_id
        self.max_steps = max_steps
        self.max_search_results = max_search_results

    def run(
        self,
        question: ForecastQuestion,
        market_price: float | None = None,
        evidence: list[SearchResult] | None = None,
    ) -> AgentForecastArtifact:
        """在预算内开展研究；缺乏依据的尝试会保留为弃答结果。"""
        if self.max_steps < 1 or self.max_search_results < 1:
            raise ValueError("Research budgets must be positive")
        cutoff = date.fromisoformat(question.cutoff_date) if question.cutoff_date else None
        messages = [
            ChatMessage(role="system", content=AGENT_SYSTEM_PROMPT),
            ChatMessage(
                role="user", content=build_step_prompt(question, market_price, self.max_steps)
            ),
        ]
        traces: list[AgentTrace] = []
        sources = eligible_results(evidence or [], cutoff)
        if sources:
            traces.append(AgentTrace(step=0, action="supplied_evidence", results=sources))
            messages.append(ChatMessage(role="user", content=format_search_results(sources)))
        total_tokens = TokenUsage()
        queries_made = 0
        p_yes = None
        rationale = ""
        raw_action = {}
        reason = "Budget exhausted without a supported forecast"
        status = "abstained"

        for step in range(1, self.max_steps + 2):
            synthesis_only = step > self.max_steps
            if synthesis_only:
                if not sources:
                    break
                messages.append(
                    ChatMessage(
                        role="user",
                        content=(
                            "Search budget exhausted. Use only the retained evidence to forecast, "
                            "citing its URL or title. If it is insufficient, abstain. No further search."
                        ),
                    )
                )
            try:
                response, usage = self.llm.complete_with_usage(messages, json_mode=True)
            except Exception as exc:
                reason = f"Model call failed ({type(exc).__name__})"
                status = "failed"
                traces.append(AgentTrace(step=step, action="provider_error", llm_raw=reason))
                break
            total_tokens = total_tokens + usage
            messages.append(ChatMessage(role="assistant", content=response))
            action = parse_json(response)
            action_type = action.get("action", "invalid")
            if action_type == "search" and not synthesis_only:
                query = action.get("query", "")
                results = self.executor.execute_search(query, self.max_search_results, cutoff)
                log = self.executor.execution_log[-1]
                queries_made += int(log.status in {"success", "error"})
                sources.extend(results)
                traces.append(
                    AgentTrace(
                        step=step, action="search", query=query, results=results, llm_raw=response
                    )
                )
                messages.append(
                    ChatMessage(
                        role="tool",
                        content=(
                            format_search_results(results)
                            if results
                            else f"No eligible evidence. Search status: {log.status}. {log.result_preview}"
                        ),
                    )
                )
                continue
            traces.append(AgentTrace(step=step, action=str(action_type), llm_raw=response))
            if action_type == "abstain":
                reason = str(action.get("rationale") or "Model reported insufficient evidence")
                break
            if action_type == "forecast":
                try:
                    if isinstance(action["p_yes"], bool):
                        raise ValueError("Probability must be a number, not a boolean")
                    candidate = float(action["p_yes"])
                    validate_probabilities([candidate])
                except (KeyError, TypeError, ValueError):
                    reason = "Invalid probability; forecast rejected"
                else:
                    explanation = action.get("rationale")
                    if not sources:
                        reason = "No eligible evidence; forecast rejected"
                    elif not isinstance(explanation, str) or not explanation.strip():
                        reason = "Missing rationale; forecast rejected"
                    elif not any(
                        (r.url and r.url in explanation) or (r.title and r.title in explanation)
                        for r in sources
                    ):
                        reason = "Rationale must identify a retained source URL or title"
                    else:
                        p_yes, rationale, raw_action = candidate, explanation, action
                        status = "accepted"
                        break
            else:
                reason = "Invalid action or search requested after the budget was exhausted"
            messages.append(ChatMessage(role="tool", content=reason))

        return AgentForecastArtifact(
            agent_id=self.agent_id,
            p_yes=p_yes,
            rationale=rationale,
            traces=traces,
            status=status,
            failure_reason=None if status == "accepted" else reason,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            execution_mode=(
                "synthetic"
                if isinstance(self.executor.search, MockSearchClient)
                or any(
                    label in getattr(self.llm, "model_name", "").lower()
                    for label in ("mock", "synthetic")
                )
                else "live"
            ),
            confidence=extract_confidence(raw_action) if p_yes is not None else 0.0,
            sentiment=extract_sentiment(p_yes) if p_yes is not None else Sentiment.NEUTRAL,
            key_findings=extract_key_findings(rationale),
            evidence_quality=assess_evidence_quality(len(sources), queries_made),
            uncertainties=extract_uncertainties(rationale),
            token_usage=total_tokens,
            search_queries_made=queries_made,
            sources_consulted=len(sources),
        )


# %% [markdown]
# <a id="running-the-research-agent"></a>
#
# ## 运行研究智能体
#
# 问题来自 `agent_fixtures.py` 中的 `CHAPTER_CONTESTED_QUESTION`：*“美联储会在 2026 年加息吗？”*。
# 这里所说的“有争议”有特定含义：同一智能体的两次运行对此问题得出了相反结论，因此本章凡是讨论
# 分歧都会使用此问题。[`07_adversarial_debate`](07_adversarial_debate.ipynb) 会让智能体对此展开
# 辩论；[`08_forecasting_pipeline`](08_forecasting_pipeline.ipynb) 会在此问题上运行完整流水线。
# [`06_multi_agent_research`](06_multi_agent_research.ipynb) 则使用配套的 `CHAPTER_CLEAR_QUESTION`，
# 各智能体对此意见一致，因此可以比较这两类问题。
#
# 默认路径下，Notebook 会重放固定捕获记录，而不会发起调用；下方单元会报告所读取捕获记录中的提供方、
# 搜索工具和捕获日期。若设置 `RUN_LIVE = True` 并配置 `ANTHROPIC_API_KEY` 和 `TAVILY_API_KEY`，
# 则会转而预测当前问题，结果不会与下方数值相同。

# %%
if RUN_LIVE:
    llm = create_llm_client(LLM_PROVIDER)
    search = create_search_client()

    # 使用 TracingLLMClient 包装客户端，以便将每条提示词和原始回复都记录到 Notebook 末尾持久化的运行轨迹中。
    tracer_0 = trace_llm(llm, label="agent_0")
    agent = ResearchAgent(
        llm=tracer_0,
        search=search,
        agent_id="agent_0",
        max_steps=MAX_STEPS,
        max_search_results=MAX_SEARCH_RESULTS,
    )

    question = get_chapter_contested_question()
    provider_name = llm.model_name
    search_name = type(search).__name__
    artifact = agent.run(question)
else:
    # 重放：重新加载固定轨迹，并恢复其中保存的两个智能体。第一个是此处检查的单智能体预测；第二个是
    # 后续展示的预览配对。显示单元会直接使用它们，不作修改。
    pinned_run = RunTrace.load(TRACES_DIR / PINNED_TRACE)
    question = pinned_run.question_obj()
    provider_name = pinned_run.provider
    search_name = "replay (pinned trace)"
    replayed_artifacts = pinned_run.agent_artifacts()
    artifact = replayed_artifacts[0]

print(f"Mode: {'LIVE' if RUN_LIVE else 'REPLAY (pinned 2026-06-09 trace)'}")
print(f"Provider: {provider_name}")
print(f"Search: {search_name}")
print(f"Question: {question.question}\n")

# %% [markdown]
# <a id="inspecting-the-forecast-artifact"></a>
#
# ## 检查预测产物
#
# 一个对象保存运行产生的所有内容。前三个字段是模型给出的结果；其余字段由上方的提取函数计算，
# 并在打印时标注为启发式指标，以免把派生类别误认为测量值。

# %%
print("=== Forecast ===")
print(f"Agent:       {artifact.agent_id}")
print(f"Status:      {artifact.status}")
print(f"p(YES):      {artifact.p_yes}")
if artifact.failure_reason:
    print(f"Reason:      {artifact.failure_reason}")
print(f"Confidence:  {artifact.confidence:.2f}")
print(f"Sentiment:   {artifact.sentiment.value}")
print(f"Evidence:    {artifact.evidence_quality.value}")
print(f"Queries:     {artifact.search_queries_made}")
print(f"Sources:     {artifact.sources_consulted}")
print(f"Tokens:      {artifact.token_usage.total_tokens:,}")

# %%
print(f"\nRationale:\n{artifact.rationale[:400]}")

# %%
if artifact.key_findings:
    print("\nKey Findings:")
    for f in artifact.key_findings:
        print(f"  • {f}")

if artifact.uncertainties:
    print("\nUncertainties:")
    for u in artifact.uncertainties:
        print(f"  • {u}")

# %% [markdown]
# <a id="execution-trace"></a>
#
# ## 执行轨迹
#
# 每条搜索查询及其结果都会被记录在轨迹中。`agent_observability` 中的 `show_agent_timeline` 会
# 按顺序呈现整个运行：每条查询、返回的文档（标题、日期、URL 和摘要），以及带完整理由的预测。这是
# 后续多智能体 Notebook 会复用的单智能体可观测性视图。

# %%
print(show_agent_timeline(artifact))

# %% [markdown]
# <a id="tool-execution-audit"></a>
#
# ## 工具执行审计
#
# 上方时间线根据智能体自身的轨迹组装，也就是模型对运行的描述。`ToolExecutor` 会独立保存第二份
# 记录，记录实际收到的调用。实时运行日志包含每次调用的 `duration_ms`；固定轨迹不会持久化墙钟时间，
# 因为一台机器测得的耗时无法在其他机器上复现，所以重放路径会根据已保存轨迹重建查询、状态和结果数。
#
# 这里用表格而非对齐文本展示相同的三个字段，以便排序、筛选和连接，而无需解析字符串。

# %%
if RUN_LIVE:
    audit_df = (
        pl.DataFrame(
            [
                {
                    "query": entry.args.get("query", "?"),
                    "status": entry.status,
                    "duration_ms": round(entry.duration_ms, 1),
                }
                for entry in agent.executor.execution_log
            ]
        )
        if agent.executor.execution_log
        else pl.DataFrame({"query": [], "status": [], "duration_ms": []})
    )
else:
    # 重放：根据已保存的智能体轨迹重建搜索审计记录。
    search_steps = [t for t in artifact.traces if t.action == "search"]
    audit_df = (
        pl.DataFrame(
            [
                {
                    "query": t.query or "?",
                    "status": "ok",
                    "results": len(t.results),
                }
                for t in search_steps
            ]
        )
        if search_steps
        else pl.DataFrame({"query": [], "status": [], "results": []})
    )
audit_df

# %% [markdown]
# 新鲜度检查通过；一致性检查则报告无需执行截止日期约束。这说明的是问题本身，而非运行缺陷。
# 捕获时 `CHAPTER_CONTESTED_QUESTION` 尚未解决，因此其 `cutoff_date=""`：它询问 2026 年剩余
# 时间会发生什么，当天可获取的文档中不可能已有答案，也无需排除任何日期。门槛没有内容可检查，
# 正是正确结果。对于 `agent_fixtures.py` 中已解决的问题，各自都带有截止日期，门槛会发挥作用；
# 读取截止日期之后的信息，正是伪造预测结果的方式。
#
# 覆盖度则是另一回事，其失败更多反映适配器的局限，而非智能体问题。上方每项内容都标为
# `search_results`，因为轨迹记录了智能体搜索了什么，却没有记录它将各项结果判断为什么证据。覆盖度
# 门槛要求 `base_rate` 项，但无法找到；无论智能体研究得多充分，适配器都无法提供此信息。若将其
# 解读为“智能体漏掉了基准率”，就是把重建方式的局限误当成运行结论。
#
# 这与 [`03_state_and_memory`](03_state_and_memory.ipynb) 从另一角度提出的观点一致：证据类型是在
# 收集时作出的判断，事后根据轨迹写入的记录无法恢复它。若智能体需要通过覆盖度门槛，就必须在运行
# 过程中写入状态，并在每项结果到达时进行分类，而不能等到最后再从日志推断类别。

# %% [markdown]
# <a id="agent-summary-format"></a>
#
# ## 智能体摘要格式
#
# 多个智能体并行运行时，会将其预测汇总供监督者和辩论阶段使用。下游采用此格式。


# %%
def format_agent_summary(a: AgentForecastArtifact) -> str:
    """将智能体产物格式化为供监督者/辩论提示词使用的摘要。"""
    lines = [
        f"Agent: {a.agent_id}",
        f"Probability (p_yes): {a.p_yes}",
        f"Status: {a.status}",
        f"Confidence: {a.confidence:.2f}",
        f"Rationale: {a.rationale}",
    ]
    if a.key_findings:
        lines.append("Key findings:")
        for f in a.key_findings[:3]:
            lines.append(f"  - {f}")
    for trace in a.traces:
        for source in trace.results:
            lines.append(f"Source: {source.title} | {source.url}")
            lines.append(f"Excerpt: {(source.snippet or '')[:400]}")
    return "\n".join(lines)


# %%
print(format_agent_summary(artifact))

# %% [markdown]
# <a id="two-agents-one-question"></a>
#
# ## 两个智能体，一个问题
#
# 使用同一个类但指定不同 ID，即可得到第二个样本。除此之外没有区别：问题相同、提示词相同、搜索
# 工具相同、模型相同。下方两个概率仍然不同，这正是本章其余内容要探讨的现象。这里没有识别这种
# 变化来自何处——每次搜索返回了哪些文档，以及模型自身的采样；[`06_multi_agent_research`](06_multi_agent_research.ipynb)
# 也不会识别原因，它会运行足够多的副本，使差异范围值得观察。

# %%
if RUN_LIVE:
    tracer_1 = trace_llm(llm, label="agent_1")
    agent_b = ResearchAgent(llm=tracer_1, search=search, agent_id="agent_1", max_steps=MAX_STEPS)
    artifact_b = agent_b.run(question)
else:
    # 重放：固定轨迹中保存的第二个智能体就是此次预览运行。
    artifact_b = replayed_artifacts[1]

for a in [artifact, artifact_b]:
    print(f"{a.agent_id}: status={a.status}, p_yes={a.p_yes}")
if artifact.p_yes is not None and artifact_b.p_yes is not None:
    print(f"Difference: {abs(artifact.p_yes - artifact_b.p_yes):.2f}")

# %% [markdown]
# **解读**：捕获的智能体采用了不同的搜索方式和证据权重。概率差异可能反映检索、采样、提示词和
# 模型偏差。这两次运行无法单独识别这些影响，也不能证明信息彼此独立。Notebook 06 和 07 会在
# 其他问题上检查集成和辩论；要评估它们是否提升了预测能力，还需要使用已解决且可比较的问题运行。

# %% [markdown]
# <a id="persisting-the-run-trace"></a>
#
# ## 持久化运行轨迹
#
# 产物保存结构化预测；每个智能体周围包装的 `TracingLLMClient` 保存原始对话。`RunTrace.capture`
# 会将两者打包到 `forecast_traces/` 下的同一个 JSON 记录中，包括问题、两个智能体产物和每条提示词/
# 回复；多智能体 Notebook（NB06–NB08）也会写入同样可审计的格式。使用 `RunTrace.load` 重新加载，
# 即可准确重放智能体看到和说出的内容——上方默认 `RUN_LIVE = False` 路径就是这样做的。实时运行会在
# 此处写入新的轨迹；默认重放运行则只报告已加载的固定轨迹，不会覆盖它。

# %%
if RUN_LIVE:
    run = RunTrace.capture(
        notebook="04_research_agent",
        provider=provider_name,
        question=question,
        params={"max_steps": MAX_STEPS, "max_search_results": MAX_SEARCH_RESULTS},
        agents=[artifact, artifact_b],
        notes="Single research agent plus a two-agent preview on the contested question.",
        llm_calls=merge_calls(tracer_0, tracer_1),
    )
    trace_path = run.save()
    print(
        f"Saved {len(run.llm_calls)} model calls "
        f"({run.total_tokens():,} tokens) → {trace_path.relative_to(trace_path.parents[1])}"
    )
else:
    # 重放：报告加载的固定轨迹，而不是写入新文件。
    run = pinned_run
    trace_path = TRACES_DIR / PINNED_TRACE
    print(
        f"Replayed {len(run.llm_calls)} model calls "
        f"({run.total_tokens():,} tokens) from {trace_path.name}"
    )


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **ResearchAgent** 将 ReAct 循环与丰富输出提取结合起来——每个预测都附带置信度、情绪、证据质量
#    和不确定性。
# 2. **结构化产物**：`AgentForecastArtifact` 保存完整运行记录——概率、推理、轨迹和 token 用量。
# 3. **稳健解析**：JSON 提取可以妥善处理 Markdown 代码块和格式错误的 LLM 输出。
# 4. **可复用**：此类是多智能体（NB06）、辩论（NB07）和完整流水线（NB08）Notebook 的构建模块。
# 5. **Token 跟踪**：每次 LLM 调用都会计量，以便分析成本。
#
# **下一步**：[`aggregation`](05_aggregation_math.ipynb)——组合多个概率估计的数学基础（Neyman 极值化、
# 加权聚合）。
#
# **书中对应内容**：第 24.6 节讨论智能体设计模式，包括智能体复杂度与预测校准之间的权衡。

# %% [markdown]
# <a id="failure-test-a-probability-without-evidence"></a>
#
# ### 失败测试：概率没有证据支持
#
# 这个脚本模型会故意在获取证据前尝试预测。实际研究循环必须保留该尝试并弃答。此处不涉及实时模型调用或虚构的性能结果。


# %%
class UnsupportedForecastFixture:
    model_name = "synthetic-failure-fixture"

    def complete_with_usage(self, messages, **kwargs):
        return '{"action":"forecast","p_yes":0.9,"rationale":"No sources consulted"}', TokenUsage()


unsupported = ResearchAgent(UnsupportedForecastFixture(), max_steps=1).run(
    ForecastQuestion("Deliberately unsupported teaching forecast")
)
assert unsupported.status == "abstained" and unsupported.p_yes is None
print(unsupported.status, unsupported.failure_reason)

# %% [markdown]
# <a id="fresh-verification-of-the-current-loop"></a>
#
# ## 对当前循环进行最新验证
#
# 这份 2026 年 10 月 2 日捕获记录针对尚未解决的十月 FOMC 问题，使用了真实 Sonnet 4.6 和 Tavily
# 调用。请将其保留的证据和模型输入/输出与上方六月原始捕获记录一起检查。该预测没有结果评分；接受
# 只表示概率、理由和符合条件的引用证据均有效。

# %%
verified_run = RunTrace.load(TRACES_DIR / "verified_research_20261002T193656Z_f169a52a0918.json")
print(verified_run.question_obj().question)
print(f"Status: {verified_run.status}; p={verified_run.final_probability}")
print(f"Model calls: {len(verified_run.llm_calls)}; tokens: {verified_run.total_tokens():,}")
print(verified_run.agent_artifacts()[0].rationale)
print(show_agent_timeline(verified_run.agent_artifacts()[0]))
