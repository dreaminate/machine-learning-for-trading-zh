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
# <a id="llm-providers-and-the-react-loop"></a>
#
# # LLM 提供方与 ReAct 循环
#
# **Docker 镜像**：`ml4t`
#
# **预测智能体**通过决定要查询什么、阅读返回结果并最终给出数值来回答问题。这与前面章节中的
# 模型属于不同的程序形态：后者接收准备好的特征矩阵，并据此生成预测。本 Notebook 构建一个
# 最小但实用的版本：循环交替执行推理（判断还缺少什么）和行动（获取所需信息），并由可随时替换、
# 而无需改动循环的语言模型提供支持。
#
# **学习目标**：
# - 通过包含两个方法的统一接口调用五种语言模型后端，使相同的智能体代码既能使用免费的本地模型，
#   也能使用商业 API。
# - 编写交替进行推理和工具调用的循环（**ReAct** 模式），并使其在生成预测或达到设定的步数预算时停止。
# - 根据声明的动作模式验证模型回复后再执行，并将格式错误的回复交还模型修正。
# - 阅读已保存的运行记录，查看发起了哪些搜索、返回了什么结果，以及循环如何处理每项结果。
#
# **书中对应内容**：第 24 章第 24.1–24.2 节（从预测函数到智能体工作流；认知架构）
#
# **前置条件**：无。这是第 24 章实践部分的第一个 Notebook。

# %%
"""LLM 提供方与 ReAct 循环：支持多提供方的智能体推理。"""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import json
from datetime import date

from agent_fixtures import get_live_question
from agent_observability import TRACES_DIR, RunTrace, trace_llm
from agent_pipeline import validate_probabilities
from agent_providers import ChatMessage, MockLLMClient, TokenUsage, create_llm_client
from agent_schemas import AgentForecastArtifact, AgentTrace, ForecastQuestion
from agent_tools import ToolExecutor, create_search_client, format_search_results

# %% tags=["parameters"]
# 默认的 RUN_LIVE=False 会重放一个固定的 claude-sonnet + Tavily 运行记录：Notebook 重新加载
# 下方命名的已保存轨迹，不发起 API 调用，并复现捕获的 ReAct 会话，因此输出稳定且与说明一致。若要
# 获取新的实时问题并让智能体回答，请将 RUN_LIVE 设为 True（并在 .env 中设置 LLM_PROVIDER、
# LLM_API_KEY 和 TAVILY_API_KEY）；该路径会发起真实调用，无法复现。
RUN_LIVE = False
PINNED_TRACE = "01_react_reasoning_20260615T191047Z_04eb6e7c603d.json"

LLM_PROVIDER = ""  # 留空时读取 .env；设为 "mock" 时选择合成夹具
MAX_STEPS = 6

# %% [markdown]
# <a id="the-llm-provider-protocol"></a>
#
# ## LLM 提供方协议
#
# 本章的每个 Notebook 都通过相同的 `LLMClient` **协议**访问语言模型：任何提供方类都必须实现
# 一对方法签名，不依赖共用基类，也不会让调用者接触供应商 SDK。
#
# - `complete(messages) → str` 返回回复文本。
# - `complete_with_usage(messages) → (str, TokenUsage)` 返回文本及提示词和生成部分的 token
#   数量，据此可以衡量一次运行的成本。
#
# 这两个方法构成了有意设定的最小接口。提供方的其他能力，例如流式输出、原生工具调用或推理预算，
# 在不同供应商之间各不相同；如果智能体依赖其中任何一项，就无法再轻易切换提供方。
#
# 下方单元会发送一道算术题。答案本身没有价值；它只是用来确认客户端已创建、密钥已被接受且收到
# 了回复，然后循环才会开始为真实提示词付费。重放路径不会创建客户端，因此回复来自已保存的记录。

# %% [markdown]
# **可选依赖**（用于真实 LLM 和网页搜索；本章无需这些依赖也可以离线重放）：
#
# ```bash
# uv pip install anthropic openai httpx        # cloud providers
# # Ollama (free, local) - install from https://ollama.com, then:
# #   ollama serve && ollama pull qwen3:8b
# ```
#
# 然后在仓库根目录的 `.env` 中设置提供方（先复制配置文件：`cp .env.example .env`）。需要设置
# 以下三项——**不要设置 base URL**：
#
# - `LLM_PROVIDER` - `deepseek` | `openrouter` | `openai` | `anthropic` | `google` | `ollama` | `mock`
# - `LLM_API_KEY` - 该提供方的密钥
# - `LLM_MODEL` - *可选*；留空时使用提供方默认模型
# - `TAVILY_API_KEY` - 网页搜索（[tavily.com](https://tavily.com)）
#
# 实时模式会自动加载 `.env`。若缺少实时凭据，会明确报错；只有用于带标签的合成测试夹具时才选择
# `mock`。运行 `uv run python check_env.py` 可确认将使用哪个模型。

# %%
if RUN_LIVE:
    llm = create_llm_client(LLM_PROVIDER)
    provider_name = llm.model_name
    response = llm.complete(
        [ChatMessage(role="user", content="What is 2 + 2? Reply with just the number.")]
    )
else:
    # 重放：重新加载固定轨迹；提供方名称和预热回复来自已保存的运行记录，不会创建实时客户端。
    pinned_run = RunTrace.load(TRACES_DIR / PINNED_TRACE)
    llm = None
    provider_name = pinned_run.provider
    response = pinned_run.params.get("warmup_response", "")

print(f"Mode:     {'LIVE' if RUN_LIVE else 'REPLAY (pinned trace)'}")
print(f"Provider: {provider_name}")
print(f"Response: {response[:200]}")

# %% [markdown]
# <a id="the-forecasting-question"></a>
#
# ## 预测问题
#
# 智能体面对的是一个**预测市场**问题：若某项事件在指定日期前发生，合约就会兑付，因此合约价格
# 代表市场认为事件会发生的概率。Polymarket 会公开这些问题；这里使用尚未解决的问题很有帮助，
# 因为它关系到如何评估语言模型的预测能力。如果问题答案已包含在模型训练数据中，测试的就是回忆能力，
# 而不是预测能力。开放问题根本不在训练数据中，若要对此作出判断，唯一办法就是去搜集信息。
#
# 重放路径中的问题来自已保存的记录。实时路径会由 `get_live_question` 调用 Polymarket API；
# 若调用失败，则回退到固定的演示问题，因此即使没有网络，Notebook 仍可运行。

# %%
question = get_live_question() if RUN_LIVE else pinned_run.question_obj()
print(f"Question: {question.question}")
if question.resolution_date:
    print(f"Resolves: {question.resolution_date}")
if question.current_market_price is not None:
    print(f"Market:   {question.current_market_price:.0%}")
if question.resolved_outcome is not None:
    print(f"Outcome:  {'YES' if question.resolved_outcome == 1.0 else 'NO'}")
else:
    print("Status:   OPEN (unresolved)")

# %% [markdown]
# <a id="building-the-react-agent"></a>
#
# ## 构建 ReAct 智能体
#
# ReAct 模式在循环中交替执行**推理**（思考接下来该做什么）和**行动**（调用工具）。这里的智能体
# 恰好有两种动作：
#
# - `{"action": "search", "query": "..."}`：搜索网页证据。
# - `{"action": "forecast", "p_yes": 0.XX, "rationale": "..."}`：给出概率。
#
# 下方会完整展示提示词，而不是将其隐藏在辅助函数中，因为告知模型的内容与调用模型的循环同样属于
# 程序的一部分。本章其余部分重建的系统 AIA Forecaster（Alur 等人，2025）也采用相同的双动作模式。

# %%
SYSTEM_PROMPT = """\
You are a forecasting agent in a multi-agent forecasting system.

Your job:
1) Gather evidence by issuing web/news search queries when needed.
2) Then produce a binary probability forecast for the question.

You must follow the action schema exactly and output valid JSON only.
You must not browse prediction market prices unless they are explicitly provided."""
SYSTEM_PROMPT += (
    "\nCite a retained source URL or title in the rationale. Abstain if evidence is insufficient."
)

# %% [markdown]
# <a id="step-prompt"></a>
#
# ### 步骤提示词
#
# 步骤提示词包含问题、可选的市场背景和动作模式。智能体每一步必须恰好输出一个 JSON 动作。


# %%
def build_step_prompt(q: ForecastQuestion, market_price: float | None = None) -> str:
    """将问题上下文格式化为步骤提示词。"""
    prompt = f"QUESTION:\n{q.question}\n\n"
    if q.description:
        prompt += f"MARKET CONTEXT:\n{q.description}\n\n"
    if market_price is not None:
        prompt += f"MARKET IMPLIED PROBABILITY (p_yes):\n{market_price}\n\n"
    prompt += (
        "SEARCH BUDGET: search only when a specific fact is missing; do not "
        "reformulate a query you already ran. Once you have a base rate and the "
        "current signal, forecast.\n\n"
        "NEXT ACTION SCHEMA (output JSON only):\n"
        'If you need more info:\n{"action":"search","query":"..."}\n'
        "If you are ready to forecast:\n"
        '{"action":"forecast","p_yes":0.XX,"rationale":"short explanation '
        'grounded in evidence and base rates"}\n\n'
        'If evidence is insufficient: {"action":"abstain","rationale":"why"}\n'
        "Pick exactly one action."
    )
    return prompt


# %% [markdown]
# <a id="session-setup"></a>
#
# ### 会话设置
#
# 会话开始时有三项状态。**截止日期**是搜索工具可以返回文档的最晚日期，这可以防止智能体预测
# 过去的问题时读到答案。工具执行器持有搜索客户端，是循环访问外部世界的唯一通道。消息列表从系统
# 提示词和第一条步骤提示词开始，每轮增加两项：模型的回复以及工具的返回结果。


# %%
def _init_react_session(
    question: ForecastQuestion,
    search_client,
    market_price: float | None,
) -> tuple[date | None, ToolExecutor, list[ChatMessage]]:
    """为一次 ReAct 运行构造截止日期、工具执行器和初始消息。"""
    cutoff = date.fromisoformat(question.cutoff_date) if question.cutoff_date else None
    executor = ToolExecutor(search=search_client)
    messages = [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=build_step_prompt(question, market_price)),
    ]
    return cutoff, executor, messages


# %% [markdown]
# <a id="the-react-loop"></a>
#
# ### ReAct 循环
#
# 每次迭代中，LLM 决定要做什么（搜索或预测），我们执行该动作，再将观察结果反馈给模型。智能体
# 发出 `forecast` 动作或达到步数上限时，循环终止。`p_yes` 必须是 [0, 1] 范围内的有限数值，并附有
# 指明保留证据的理由。无效或缺乏支持的输出会被拒绝。预算耗尽时可以弃答，而不必强行给出概率。


# %%
def run_react_agent(
    llm,
    search_client,
    question: ForecastQuestion,
    max_steps: int = 5,
    market_price: float | None = None,
) -> tuple[float | None, str, list[AgentTrace], TokenUsage]:
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    cutoff, executor, messages = _init_react_session(question, search_client, market_price)
    traces, sources = [], []
    total_tokens = TokenUsage()
    reason = "Budget exhausted without a supported forecast"
    for step in range(max_steps + 1):
        synthesis_only = step == max_steps
        if synthesis_only:
            if not sources:
                break
            messages.append(
                ChatMessage(
                    role="user",
                    content="No more searches. Cite retained evidence and forecast, or abstain.",
                )
            )
        try:
            raw, usage = llm.complete_with_usage(messages, json_mode=True)
        except Exception as exc:
            reason = f"Model call failed ({type(exc).__name__})"
            traces.append(AgentTrace(step=step, action="provider_error", llm_raw=reason))
            break
        total_tokens += usage
        messages.append(ChatMessage(role="assistant", content=raw))
        try:
            action = json.loads(raw)
            if not isinstance(action, dict):
                raise ValueError("Action must be an object")
        except (ValueError, TypeError):
            action = {}
        kind = action.get("action", "invalid")
        if kind == "search" and not synthesis_only:
            query = action.get("query", "")
            results = executor.execute_search(query, max_results=5, cutoff_date=cutoff)
            sources.extend(results)
            traces.append(
                AgentTrace(step=step, action="search", query=query, results=results, llm_raw=raw)
            )
            messages.append(ChatMessage(role="tool", content=format_search_results(results)))
            print(f"Step {step}: search -> {len(results)} eligible results")
            continue
        traces.append(AgentTrace(step=step, action=str(kind), llm_raw=raw))
        if kind == "abstain":
            reason = str(action.get("rationale") or "Insufficient evidence")
            break
        try:
            if kind != "forecast":
                raise ValueError("Invalid action or exhausted search budget")
            if isinstance(action["p_yes"], bool):
                raise ValueError("Probability must be a number, not a boolean")
            probability = float(action["p_yes"])
            validate_probabilities([probability])
            rationale = action.get("rationale")
            if not isinstance(rationale, str) or not any(
                (s.url and s.url in rationale) or (s.title and s.title in rationale)
                for s in sources
            ):
                raise ValueError("Forecast needs a rationale identifying retained evidence")
        except (KeyError, TypeError, ValueError) as exc:
            reason = str(exc)
            messages.append(ChatMessage(role="tool", content=reason))
            continue
        return probability, rationale, traces, total_tokens
    return None, reason, traces, total_tokens


# %% [markdown]
# <a id="running-the-agent"></a>
#
# ## 运行智能体
#
# 智能体每轮都会选择继续搜索，或给出一个概率。下方按每轮一行展示记录的会话。
#
# 默认重放路径中的运行没有生成预测。模型不断搜索有关 2026 年利率路径是否已经确定的证据，找到
# 了支持相反观点的报道，并耗尽了所有轮次。这是智能体在预算限制下常见的失败，因此
# `run_react_agent` 会返回明确的无答案值，而非概率：若调用方把该值当作预测，就会将智能体未作
# 判断的情况记录成自信的五五开。本 Notebook 末尾的模拟客户端则走另一条路径并给出预测。

# %%
if RUN_LIVE:
    search_client = create_search_client()
    search_name = type(search_client).__name__
    # 包装客户端，以便将每条提示词和回复都记录到运行轨迹中。
    tracer = trace_llm(llm, label="react_agent")
    print(f"Search: {search_name}\n")
    print(f"Question: {question.question}\n")
    p_yes, rationale, traces, tokens = run_react_agent(
        tracer, search_client, question, max_steps=MAX_STEPS
    )
else:
    # 重放：恢复固定的智能体记录，并重建实时运行时 run_react_agent 逐步打印的日志。
    artifact = pinned_run.agent_artifacts()[0]
    p_yes, rationale, traces, tokens = (
        artifact.p_yes,
        artifact.rationale,
        artifact.traces,
        artifact.token_usage,
    )
    if not any(t.action == "forecast" for t in traces):
        p_yes = None
        rationale = "No forecast action in this capture; the saved 0.5 is a legacy sentinel"
    search_name = pinned_run.params.get("search_client", "replay (pinned trace)")
    print(f"Search: {search_name}\n")
    print(f"Question: {question.question}\n")
    for t in traces:
        if t.action == "search":
            print(f'  Step {t.step}: search("{t.query}") → {len(t.results)} results')
        elif t.action == "forecast":
            print(f"  Step {t.step}: forecast → p_yes={p_yes:.2f}")

# %%
print("--- Forecast ---" if p_yes is not None else "--- Abstention ---")
print(f"p(YES) = {p_yes}")
print(f"Rationale: {rationale}")
print(f"Tokens: {tokens.total_tokens:,}")

# %% [markdown]
# <a id="inspecting-the-execution-trace"></a>
#
# ## 检查执行轨迹
#
# 每一步都会记录为 `AgentTrace`。这对于**可审计性**至关重要：在生产环境中，需要知道发出了哪些
# 查询、返回了什么结果，以及 LLM 如何得出预测。

# %%
print(f"Total steps: {len(traces)}")
print(f"Token usage: {tokens.total_tokens:,} tokens\n")

for t in traces:
    if t.action == "search":
        print(f'Step {t.step} [SEARCH] query="{t.query}"')
        for r in t.results[:3]:
            print(f"  → {r.title[:70]}")
    elif t.action == "forecast":
        data = json.loads(t.llm_raw) if t.llm_raw else {}
        print(f"Step {t.step} [FORECAST] p_yes={data.get('p_yes', '?')}")
    print()

# %% [markdown]
# <a id="persisting-the-run"></a>
#
# ## 持久化运行记录
#
# 实时运行依赖三项明天可能不复存在的内容：尚未解决的市场问题、搜索 API 当天返回的文档，以及
# 特定版本的模型。将问题、智能体步骤和完整提示词—回复对话写入 `forecast_traces/` 下的同一个
# JSON 文件，就能固定这三项内容。`RUN_LIVE = False` 时会读取该文件，因此无论读者配置了哪个
# 提供方或搜索后端，上方打印的会话都相同；数月后也可以重新检查这次运行。

# %%
if RUN_LIVE:
    artifact = AgentForecastArtifact(
        agent_id="react_agent",
        p_yes=p_yes,
        rationale=rationale,
        traces=traces,
        token_usage=tokens,
        status="accepted" if p_yes is not None else "abstained",
        failure_reason=rationale if p_yes is None else None,
        execution_mode="synthetic" if "mock" in llm.model_name else "live",
        search_queries_made=sum(1 for t in traces if t.action == "search"),
        sources_consulted=sum(len(t.results) for t in traces),
    )
    run = RunTrace.capture(
        notebook="01_react_reasoning",
        provider=provider_name,
        question=question,
        params={
            "max_steps": MAX_STEPS,
            "warmup_response": response,
            "search_client": search_name,
        },
        agents=[artifact],
        llm_calls=tracer.calls,
        notes="ReAct agent on a live prediction-market question.",
    )
    trace_path = run.save()
    print(
        f"Saved {len(run.llm_calls)} model calls ({run.total_tokens():,} tokens) → {trace_path.name}"
    )
else:
    print(
        f"Replayed {len(pinned_run.llm_calls)} model calls "
        f"({pinned_run.total_tokens():,} tokens) from {PINNED_TRACE}"
    )

# %% [markdown]
# <a id="swapping-the-backend"></a>
#
# ## 更换后端
#
# `run_react_agent` 中没有指定任何提供方。它会对传入的对象调用 `complete_with_usage`，因此
# 任何满足双方法协议的类都可以替换进来：这里使用 `MockLLMClient`，也可以使用本地 Ollama 模型或
# 商业 API。下方单元用回复预设好的模拟客户端运行相同循环；它只运行三轮，而非五轮，因为模拟客户
# 端搜索一次后就会给出预测。
#
# 在实时路径中，`create_llm_client("")` 会选择首个已配置密钥的提供方；若环境中设置了
# `LLM_PROVIDER`，则以该值为准。因此，持续集成运行无需编辑 Notebook 就可以强制使用确定性回复：
#
# ```bash
# LLM_PROVIDER=mock uv run python 24_autonomous_agents/01_react_reasoning.py
# ```
#
# 只有在 `RUN_LIVE = True` 时该变量才生效；重放路径根本不会创建客户端。

# %% [markdown]
# 六月捕获记录保留了真实搜索和模型消息。它早于新的接受检查；请检查其理由和来源，不要假设它已经
# 通过验证。当前循环会拒绝格式错误或缺乏支持的概率；只有保留了证据时，才允许再进行一次最终综合。
# 智能体可以弃答。有引用使依据可供检查，但不意味着内容自动正确。
#
# 下方的模拟示例明确是合成流程测试，不是模型评估。

# %%
mock_llm = MockLLMClient()
mock_search = create_search_client("mock")

p_mock, _, mock_traces, mock_tokens = run_react_agent(mock_llm, mock_search, question, max_steps=3)

print(f"Mock provider: {mock_llm.model_name}")
print(f"Mock steps: {len(mock_traces)}")
print(f"Mock tokens: {mock_tokens.total_tokens:,}")
print(f"Synthetic p(YES): {p_mock}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **一个接口适配任意后端。** 只调用 `complete_with_usage` 的智能体无需修改即可在免费本地模型
#    和商业 API 之间切换。应按协议编写循环，而非依赖某家供应商的 SDK。
# 2. **动作空间小，循环才可审计。** 只有两个动作时，每轮不是可重新发起的查询，就是可评分的
#    概率。增加动作，也会增加运行中可能出错但记录无法解释的情况。
# 3. **模型输出是不可信输入。** 应根据声明的模式解析输出，并将格式错误的回复交还模型修正，
#    而不是直接交给工具。
# 4. **预算耗尽必须有可区分的返回值。** 若循环在成功和失败时都返回概率，调用方就无法区分判断
#    结果和超时。应返回一个调用方必须分支处理的值，并在类型或记录中说明。
# 5. **记录完整对话，而不只是答案。** 将提示词、回复和工具结果放在同一文件中，才能在市场问题
#    结束、模型退役之后复现运行。
#
# **当前实现的已知局限。** 循环会将所有消息保留在上下文窗口中，因此长会话最终会超出窗口，且没有
# 摘要或淘汰机制。搜索结果没有发布日期，因此无法证明运行没有使用事后信息。这里只有一个智能体和
# 一个样本，概率周围没有离散度信息。此外，本实现不会给预测评分：智能体的能力取决于其历史概率
# 最终如何兑现，这需要已解决的问题和适当的评分规则。
#
# **下一步**：[`02_tool_contracts`](02_tool_contracts.ipynb) 为搜索工具增加类型化契约、
# 发布日期筛选和来源政策。
