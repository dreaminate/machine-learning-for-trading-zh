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
# <a id="full-forecasting-pipeline"></a>
#
# # 完整预测流水线
#
# **Docker 镜像**：`ml4t`
#
# 前四个 Notebook 分别构建了一个组件。本 Notebook 将它们串联运行：研究智能体组成的面板、对面板
# 进行聚合、围绕聚合结果的正反立场开展辩论，以及读取面板并针对分歧进行搜索、决定是否覆盖的监督者。
# 这就是 **AIA Forecaster** 架构。将它们组装起来的目的并非证明四个阶段胜过一个阶段，而是让这种
# 方式产生的预测在出错时可以拆解检查。
#
# 捕获时，流水线处理的两个问题都尚未解决。它会生成概率，但无法评分；也无法声称后续阶段优于前一
# 阶段。已知结果的评分见 [`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb)。
#
# **学习目标**：
# - 构建监督者，使其找出面板分歧之处、针对这些内容搜索，并返回自己的概率。
# - 根据监督者声明的置信度限制其影响，使它可以调整集成结果，而不会悄悄取而代之。
# - 将四个阶段组合为一个类，并在同一处声明所有设置。
# - 阅读逐阶段的概率路径，查看哪一阶段改变了答案。
# - 以便于后续评分流水线使用的格式记录运行。
#
# **书中对应内容**：第 24 章第 24.7 节（多智能体预测系统）和第 24.9 节（面向生产环境的准备）
#
# **前置条件**：[`04_research_agent`](04_research_agent.ipynb)、
# [`05_aggregation_math`](05_aggregation_math.ipynb)、
# [`06_multi_agent_research`](06_multi_agent_research.ipynb)、
# [`07_adversarial_debate`](07_adversarial_debate.ipynb)。

# %%
"""完整预测流水线：端到端连接智能体、辩论和监督者。"""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import math
import re
import time
from datetime import date

import polars as pl
from agent_fixtures import get_chapter_clear_question, get_chapter_contested_question
from agent_observability import (
    TRACES_DIR,
    RunTrace,
    show_agents,
    show_debate_transcript,
    show_supervisor,
    trace_llm,
)
from agent_pipeline import logodds_extremize, validate_probabilities
from agent_providers import ChatMessage, TokenUsage, create_llm_client
from agent_research import ResearchAgent, format_agent_summary, parse_json
from agent_schemas import (
    AgentForecastArtifact,
    AggregationResult,
    DebateArtifact,
    DebateRound,
    ForecastQuestion,
    ForecastResult,
    SearchResult,
    SupervisorArtifact,
)
from agent_tools import (
    SearchClient,
    ToolExecutor,
    create_search_client,
)

# %% tags=["parameters"]
# 默认重放包括此实现的一次最新捕获和两次六月的原始运行。每份记录都保留了问题、证据和模型输入/输出。
# 重放时不会发起 API 调用。若已配置提供方，可将 RUN_LIVE 设为 True 进行新运行。
RUN_LIVE = False
PINNED_TRACES = [
    "verified_pipeline_20261002T193817Z_e82b1cdb9bbb.json",  # current implementation
    "08_forecasting_pipeline_20260609T141954Z_ef5bca7b95bd.json",  # recession (clear)
    "08_forecasting_pipeline_20260609T142158Z_24e083e7fe54.json",  # 加息问题（有争议）
]

LLM_PROVIDER = ""  # 留空时读取 .env；设为 "mock" 时选择合成夹具
N_AGENTS = 3
DEBATE_ROUNDS = 3
MAX_STEPS = 5
MAX_SEARCH_RESULTS = 5

# %% [markdown]
# 最终处理提示词会接收原始问题、智能体面板和受限的后续证据，并要求返回概率、置信度标签和理由。

# %%
SUPERVISOR_DISAGREEMENTS_PROMPT = """\
You are the SUPERVISOR agent.

You receive M agent forecasts and rationales for the same question.
Your job is NOT to average them directly.

Step 1: Identify key disagreements, ambiguities, missing base rates, or claims that should be fact-checked.
Step 2: Propose up to {max_queries} clarifying search queries that would resolve these disagreements.

Output JSON only with:
{{"disagreements": ["..."], "queries": ["..."]}}

AGENT INPUTS:
{agent_summaries}"""

SUPERVISOR_FINALIZE_PROMPT = """\
You are the SUPERVISOR agent.

Given:
1) The original question
2) The set of agent forecasts and rationales
3) Additional evidence from your follow-up searches

You must output:
1) Updated forecast p_yes in [0,1]
2) Confidence in whether your update direction is correct: "high" | "medium" | "low"
3) A short rationale citing a source URL from the supplied evidence

Output JSON only:
{{"p_yes": 0.0, "confidence": "high", "rationale": "..."}}

QUESTION:
{question}

AGENT INPUTS:
{agent_summaries}

SUPERVISOR SEARCH EVIDENCE:
{supervisor_evidence}"""


# %% [markdown]
# <a id="supervisor-phase-helpers"></a>
#
# ## 监督者阶段辅助函数
#
# 监督者的三个阶段（识别、搜索、最终处理）适合拆分为自由函数。这样类本身就只需持有 LLM 和搜索
# 客户端，并将它们传入这些辅助函数。


# %%
def _supervisor_identify_disagreements(
    llm,
    agent_summaries: str,
    max_queries: int,
    artifact: SupervisorArtifact,
) -> tuple[list[str], list[str], TokenUsage]:
    """阶段 1：调用 LLM，要求识别分歧并提出澄清查询。"""
    prompt = SUPERVISOR_DISAGREEMENTS_PROMPT.format(
        max_queries=max_queries, agent_summaries=agent_summaries
    )
    raw, tokens = llm.complete_with_usage(
        [ChatMessage(role="user", content=prompt)], json_mode=True
    )
    artifact.token_usage = artifact.token_usage + tokens
    parsed = parse_json(raw)
    disagreements = [str(x) for x in parsed.get("disagreements", [])][:20]
    queries = [str(x) for x in parsed.get("queries", [])][:max_queries]
    return disagreements, queries, tokens


def _supervisor_run_searches(
    search,
    queries: list[str],
    max_search_results: int,
    cutoff_date: date | None,
) -> dict[str, list[SearchResult]]:
    """阶段 2：通过 ToolExecutor 执行澄清搜索查询。"""
    if search is None:
        return {}
    executor = ToolExecutor(search=search)
    return {
        q: executor.execute_search(q, max_results=max_search_results, cutoff_date=cutoff_date)
        for q in queries
    }


def _format_supervisor_evidence(sr: dict[str, list[SearchResult]]) -> str:
    """将搜索结果字典渲染为监督者最终处理提示词中的证据块。"""
    lines: list[str] = []
    for q, results in sr.items():
        lines.append(f"QUERY: {q}")
        for i, r in enumerate(results, start=1):
            lines.append(f"{i}. {r.title}")
            if r.url:
                lines.append(f"   URL: {r.url}")
            if r.snippet:
                lines.append(f"   {r.snippet}")
            if r.published:
                lines.append(f"   Published: {r.published}")
        lines.append("")
    return "\n".join(lines) if lines else "No additional search evidence."


def _supervisor_finalize(
    llm,
    question: str,
    agent_summaries: str,
    search_results: dict[str, list[SearchResult]],
    artifact: SupervisorArtifact,
) -> tuple[float | None, str | None, str | None, TokenUsage]:
    """阶段 3：调用 LLM，要求返回最终 p_yes、置信度和理由。"""
    evidence_text = _format_supervisor_evidence(search_results)
    prompt = SUPERVISOR_FINALIZE_PROMPT.format(
        question=question,
        agent_summaries=agent_summaries,
        supervisor_evidence=evidence_text,
    )
    raw, tokens = llm.complete_with_usage(
        [ChatMessage(role="user", content=prompt)], json_mode=True
    )
    artifact.token_usage = artifact.token_usage + tokens
    parsed = parse_json(raw)
    confidence = str(parsed.get("confidence", "")).lower()
    rationale = parsed.get("rationale")
    try:
        if isinstance(parsed["p_yes"], bool):
            raise ValueError("Probability must be a number, not a boolean")
        p_yes = float(parsed["p_yes"])
        validate_probabilities([p_yes])
        references = re.findall(r"https?://[^\s|]+", agent_summaries + "\n" + evidence_text)
        if not isinstance(rationale, str) or not any(
            ref.rstrip(".,)") in rationale for ref in references
        ):
            raise ValueError("Supervisor must cite retained evidence")
        if confidence not in ("high", "medium", "low"):
            raise ValueError("Invalid confidence")
    except (KeyError, TypeError, ValueError):
        return None, "low", "Supervisor output rejected; retain the ensemble", tokens
    return p_yes, confidence, rationale, tokens


# %% [markdown]
# <a id="the-supervisoragent-class"></a>
#
# ## SupervisorAgent 类
#
# 分为三个阶段：(1) 识别分歧；(2) 执行澄清搜索；(3) 结合证据完成最终处理。监督者只有在置信度为
# "high" 时才会覆盖集成结果，默认保留智能体多样性。


# %%
class SupervisorAgent:
    """通过澄清搜索协调智能体集成结果的监督者。"""

    def __init__(
        self,
        llm,
        search: SearchClient | None = None,
        max_queries: int = 3,
        max_search_results: int = 5,
    ) -> None:
        self.llm = llm
        self.search = search
        self.max_queries = max_queries
        self.max_search_results = max_search_results
        self.token_usage = TokenUsage()

    def run(
        self,
        question: str,
        agent_summaries: str,
        cutoff_date: date | None = None,
    ) -> SupervisorArtifact:
        """运行监督者协调流程，返回 SupervisorArtifact。"""
        self.token_usage = TokenUsage()
        self.artifact = SupervisorArtifact()
        disagreements, queries, t1 = _supervisor_identify_disagreements(
            self.llm, agent_summaries, self.max_queries, self.artifact
        )
        self.token_usage = self.token_usage + t1
        self.artifact.token_usage = self.token_usage
        self.artifact.disagreements = disagreements
        self.artifact.queries = queries

        search_results = _supervisor_run_searches(
            self.search, queries, self.max_search_results, cutoff_date
        )

        self.artifact.search_results = search_results

        p_yes, confidence, rationale, t2 = _supervisor_finalize(
            self.llm, question, agent_summaries, search_results, self.artifact
        )
        self.token_usage = self.token_usage + t2

        self.artifact.p_yes = p_yes
        self.artifact.confidence = confidence
        self.artifact.rationale = rationale
        self.artifact.token_usage = self.token_usage
        return self.artifact


# %% [markdown]
# <a id="debate-prompts-bull-from-nb07"></a>
#
# ## 辩论提示词：多头（来自 NB07）
#
# 为了使教学示例自包含，此处有意从 NB07 复制提示词。在生产环境中，这些内容应放在共享配置模块中。

# %%
BULL_PROMPT_TEMPLATE = """\
You are the BULL debater in a structured forecasting debate.

Your role is to argue for a HIGHER probability of YES for the question below.
You must present the strongest possible case for YES, backed by evidence.

QUESTION:
{question}

AGENT SUMMARIES:
{agent_summaries}

CURRENT AGGREGATE PROBABILITY: {aggregate_p_yes}

{bear_section}

Output JSON only:
{{"argument": "Your strongest case for a higher probability of YES", "p_yes": 0.XX, "key_evidence": ["evidence point 1", "evidence point 2", "evidence point 3"]}}"""


# %% [markdown]
# <a id="debate-prompts-bear-from-nb07"></a>
#
# ## 辩论提示词：空头（来自 NB07）

# %%
BEAR_PROMPT_TEMPLATE = """\
You are the BEAR debater in a structured forecasting debate.

Your role is to argue for a LOWER probability of YES for the question below.
You must present the strongest possible case for NO (or lower probability), backed by evidence.

QUESTION:
{question}

AGENT SUMMARIES:
{agent_summaries}

CURRENT AGGREGATE PROBABILITY: {aggregate_p_yes}

BULL'S ARGUMENT:
{bull_argument}
Bull's probability: {bull_probability}

You must directly address the Bull's points and explain why the probability should be lower.

Output JSON only:
{{"argument": "Your strongest case for a lower probability of YES", "p_yes": 0.XX, "key_evidence": ["evidence point 1", "evidence point 2", "evidence point 3"]}}"""


# %% [markdown]
# <a id="pipeline-helpers"></a>
#
# ## 流水线辅助函数
#
# 运行研究智能体时不提供市场价格以免锚定；可选地围绕其保留证据进行辩论，然后应用高置信度监督者
# 规则，最后执行固定的对数胜算缩放。这里采用的辩论共识规则只是示例；本例没有证明它能改善表现。


# %%
def _run_research_agents(
    llm,
    search,
    question: ForecastQuestion,
    n_agents: int,
    max_steps: int,
) -> list[AgentForecastArtifact]:
    """阶段 1：运行 N 个相同的 ResearchAgent，并收集其产物。"""
    artifacts: list[AgentForecastArtifact] = []
    for i in range(n_agents):
        agent = ResearchAgent(llm=llm, search=search, agent_id=f"agent_{i}", max_steps=max_steps)
        artifacts.append(agent.run(question, market_price=None))
    return artifacts


def _run_pipeline_debate(
    llm,
    question: str,
    agent_summaries: str,
    aggregate_p_yes: float,
    debate_rounds: int,
    consensus_threshold: float,
    artifact: DebateArtifact | None = None,
) -> DebateArtifact:
    """阶段 3：围绕辩论前的聚合结果运行多头/空头辩论。"""
    artifact = artifact if artifact is not None else DebateArtifact()
    rounds = artifact.rounds
    bear_argument: str | None = None
    bear_probability: float | None = None

    for round_num in range(1, debate_rounds + 1):
        bear_section = ""
        if bear_argument is not None:
            bear_section = (
                f"BEAR'S PREVIOUS ARGUMENT:\n{bear_argument}\n"
                f"Bear's probability: {bear_probability:.4f}\n\n"
                "You must directly address the Bear's points."
            )
        bull_prompt = BULL_PROMPT_TEMPLATE.format(
            question=question,
            agent_summaries=agent_summaries,
            aggregate_p_yes=f"{aggregate_p_yes:.4f}",
            bear_section=bear_section,
        )
        bull_raw, bull_tokens = llm.complete_with_usage(
            [ChatMessage(role="user", content=bull_prompt)], json_mode=True
        )
        artifact.token_usage = artifact.token_usage + bull_tokens
        bull_parsed = parse_json(bull_raw)
        bull_argument = bull_parsed.get("argument", "")
        if isinstance(bull_parsed["p_yes"], bool):
            raise ValueError("Probability must be a number, not a boolean")
        bull_p = float(bull_parsed["p_yes"])
        validate_probabilities([bull_p])
        bull_evidence = [str(e) for e in bull_parsed.get("key_evidence", [])]

        bear_prompt = BEAR_PROMPT_TEMPLATE.format(
            question=question,
            agent_summaries=agent_summaries,
            aggregate_p_yes=f"{aggregate_p_yes:.4f}",
            bull_argument=bull_argument,
            bull_probability=f"{bull_p:.4f}",
        )
        bear_raw, bear_tokens = llm.complete_with_usage(
            [ChatMessage(role="user", content=bear_prompt)], json_mode=True
        )
        artifact.token_usage = artifact.token_usage + bear_tokens
        bear_parsed = parse_json(bear_raw)
        bear_argument = bear_parsed.get("argument", "")
        if isinstance(bear_parsed["p_yes"], bool):
            raise ValueError("Probability must be a number, not a boolean")
        bear_probability = float(bear_parsed["p_yes"])
        validate_probabilities([bear_probability])
        bear_evidence = [str(e) for e in bear_parsed.get("key_evidence", [])]

        consensus = abs(bull_p - bear_probability) < consensus_threshold
        rounds.append(
            DebateRound(
                round_number=round_num,
                bull_argument=bull_argument,
                bull_probability=bull_p,
                bear_argument=bear_argument,
                bear_probability=bear_probability,
                consensus_reached=consensus,
                bull_key_evidence=bull_evidence,
                bear_key_evidence=bear_evidence,
            )
        )
        artifact.bull_final_probability = bull_p
        artifact.bear_final_probability = bear_probability
        artifact.consensus_reached = consensus
        artifact.early_termination = consensus and len(rounds) < debate_rounds
        if consensus:
            break

    return artifact


def _blend_final_probability(
    post_debate: float,
    supervisor_artifact: SupervisorArtifact,
) -> tuple[float, float]:
    """阶段 4 → 最终结果：根据置信度门槛决定是否采用监督者覆盖。返回 (final_p, final_confidence)。"""
    final_p = post_debate
    final_confidence = 0.5
    if supervisor_artifact.p_yes is not None and supervisor_artifact.confidence == "high":
        final_p = supervisor_artifact.p_yes
        final_confidence = 0.8
    validate_probabilities([final_p])
    # 来自论文的固定统计修正，并非在此处拟合得到的系数。
    return logodds_extremize(final_p, math.sqrt(3)), final_confidence


# %% [markdown]
# <a id="the-aiaforecaster-class"></a>
#
# ## AIAForecaster 类
#
# 核心流程仍清晰可读：研究、求均值、可选辩论、监督者、固定缩放。弃答结果保留在产物中，但不参与
# 均值。若所有研究智能体都弃答，就不会产生最终概率。这些示例按顺序运行研究智能体；应用也支持并行运行。


# %%
class AIAForecaster:
    """完整的 AIA Forecaster 流水线：智能体 → 聚合 → 辩论 → 监督者。"""

    def __init__(
        self,
        llm,
        search: SearchClient | None = None,
        n_agents: int = 3,
        max_steps: int = 5,
        debate_rounds: int = 3,
        consensus_threshold: float = 0.05,
    ) -> None:
        self.llm = llm
        self.search = search
        self.n_agents = n_agents
        self.max_steps = max_steps
        self.debate_rounds = debate_rounds
        self.consensus_threshold = consensus_threshold

    def forecast(self, question: ForecastQuestion) -> ForecastResult:
        """针对单个问题运行完整流水线。"""
        start_time = time.time()
        total_tokens = TokenUsage()
        cutoff = date.fromisoformat(question.cutoff_date) if question.cutoff_date else None

        # 阶段 1：研究智能体
        artifacts = _run_research_agents(
            self.llm, self.search, question, self.n_agents, self.max_steps
        )
        for a in artifacts:
            total_tokens = total_tokens + a.token_usage
        accepted = [a for a in artifacts if a.status == "accepted" and a.p_yes is not None]
        if not accepted:
            return ForecastResult(
                question=question,
                agents=artifacts,
                status="abstained",
                failure_reason="No accepted research forecasts",
                total_token_usage=total_tokens,
                duration_seconds=round(time.time() - start_time, 2),
            )
        probs = [a.p_yes for a in accepted]
        agent_summaries = "\n\n---\n\n".join(format_agent_summary(a) for a in accepted)

        # 阶段 2：聚合
        validate_probabilities(probs)
        agg_p = sum(probs) / len(probs)
        aggregation = AggregationResult(
            method="mean",
            raw_probability=agg_p,
            input_probabilities=probs,
        )

        # 可选教学扩展：辩论。若阶段无效，则保留为失败尝试。
        debate_artifact = None
        supervisor_artifact = None
        supervisor = None
        try:
            post_debate = agg_p
            if self.debate_rounds:
                debate_artifact = DebateArtifact()
                debate_artifact = _run_pipeline_debate(
                    self.llm,
                    question.question,
                    agent_summaries,
                    agg_p,
                    self.debate_rounds,
                    self.consensus_threshold,
                    artifact=debate_artifact,
                )
                total_tokens = total_tokens + debate_artifact.token_usage
                if debate_artifact.consensus_reached:
                    post_debate = (
                        debate_artifact.bull_final_probability
                        + debate_artifact.bear_final_probability
                    ) / 2

            supervisor = SupervisorAgent(
                llm=self.llm,
                search=self.search,
                max_queries=3,
            )
            supervisor_artifact = supervisor.run(
                question=question.question, agent_summaries=agent_summaries, cutoff_date=cutoff
            )
            total_tokens = total_tokens + supervisor_artifact.token_usage
        except Exception as exc:
            supervisor_artifact = supervisor.artifact if supervisor is not None else None
            total_tokens = TokenUsage()
            for artifact in [*artifacts, debate_artifact, supervisor_artifact]:
                if artifact is not None:
                    total_tokens = total_tokens + artifact.token_usage
            return ForecastResult(
                question=question,
                agents=artifacts,
                aggregation=aggregation,
                debate=debate_artifact,
                supervisor=supervisor_artifact,
                status="failed",
                failure_reason=str(exc),
                total_token_usage=total_tokens,
                duration_seconds=round(time.time() - start_time, 2),
            )

        # 最终阶段：根据置信度门槛决定是否覆盖
        final_p, final_confidence = _blend_final_probability(post_debate, supervisor_artifact)
        duration = time.time() - start_time

        return ForecastResult(
            question=question,
            agents=artifacts,
            aggregation=aggregation,
            debate=debate_artifact,
            supervisor=supervisor_artifact,
            final_probability=round(final_p, 4),
            final_confidence=round(final_confidence, 3),
            total_token_usage=total_tokens,
            duration_seconds=round(duration, 2),
        )


# %% [markdown]
# <a id="the-two-questions"></a>
#
# ## 两个问题
#
# 流水线会端到端处理本章固定的两个问题：`CHAPTER_CLEAR_QUESTION` 是关于衰退的问题，研究智能体在
# [`06_multi_agent_research`](06_multi_agent_research.ipynb) 中对此意见接近；`CHAPTER_CONTESTED_QUESTION`
# 是关于加息的问题，智能体在 [`07_adversarial_debate`](07_adversarial_debate.ipynb) 中对此意见分散。
# 同时运行这两个问题，可以观察各阶段在面板意见一致和不一致时分别如何工作。
#
# 捕获时，这两个问题都尚未解决，因此它们是真实预测，但也无法评分；重放单元会从记录中报告各次捕获
# 日期。默认使用重放；若设置 `RUN_LIVE = True` 并配置 `ANTHROPIC_API_KEY` 和 `TAVILY_API_KEY`，
# 则会预测当前问题。

# %%
questions = [get_chapter_clear_question(), get_chapter_contested_question()]

print(f"Forecasting {len(questions)} questions:")
for q in questions:
    market = f"{q.current_market_price:.0%}" if q.current_market_price is not None else "?"
    print(f"  • {q.question}")
    if q.resolution_date:
        print(f"    Resolves: {q.resolution_date} | Market: {market}")
    else:
        print(f"    Market: {market}")

# %% [markdown]
# <a id="running-the-pipeline"></a>
#
# ## 运行流水线

# %% [markdown]
# 实时执行集中在一个辅助函数中。只要 `RUN_LIVE` 保持为 false，下方发布路径就不会调用它。


# %%
results: list[ForecastResult] = []
run_traces = []

if RUN_LIVE:
    llm = create_llm_client(LLM_PROVIDER)
    search = create_search_client()

    # 每个问题使用一个轨迹记录器包装共享客户端，以便捕获完整的四阶段对话——研究、辩论和监督者调用，
    # 并将每个问题的运行记录分别保存为可重放的独立轨迹。
    for q in questions:
        tracer = trace_llm(llm, label="pipeline")
        forecaster = AIAForecaster(
            llm=tracer,
            search=search,
            n_agents=N_AGENTS,
            max_steps=MAX_STEPS,
            debate_rounds=DEBATE_ROUNDS,
        )
        result = forecaster.forecast(q)
        results.append(result)

        run = RunTrace.from_result(
            result,
            notebook="08_forecasting_pipeline",
            provider=llm.model_name,
            params={
                "n_agents": N_AGENTS,
                "max_steps": MAX_STEPS,
                "debate_rounds": DEBATE_ROUNDS,
                "aggregation": "mean",
                "statistical_correction_a": math.sqrt(3),
            },
            llm_calls=tracer.calls,
            notes="Teaching pipeline: research, mean, optional debate, high-only supervisor, fixed sqrt(3) scaling.",
        )
        trace_path = run.save()
        run_traces.append(run)
        print(
            f"  ✓ {q.question[:50]}... → {result.final_probability} ({result.status}) "
            f"({result.duration_seconds:.1f}s) | {len(run.llm_calls)} calls → {trace_path.name}"
        )
else:
    # 重放：为每个问题重新加载一份固定流水线轨迹，并恢复完整 ForecastResult。下方显示单元会直接使用，
    # 不作修改。
    for pinned_name in PINNED_TRACES:
        run = RunTrace.load(TRACES_DIR / pinned_name)
        result = run.forecast_result()
        results.append(result)
        run_traces.append(run)
        print(
            f"  ✓ {result.question.question[:50]}... → {result.final_probability} ({result.status}) "
            f"(replay) | {len(run.llm_calls)} calls from {pinned_name}"
        )

# %% [markdown]
# <a id="results-summary"></a>
#
# ## 结果汇总

# %%
grand_total = TokenUsage()
for r in results:
    grand_total = grand_total + r.total_token_usage

summary_df = pl.DataFrame(
    [
        {
            "question": r.question.question[:80],
            "final": round(r.final_probability, 3) if r.final_probability is not None else None,
            "status": r.status,
            "market": (
                round(r.question.current_market_price, 3)
                if r.question.current_market_price is not None
                else None
            ),
            "confidence": round(r.final_confidence, 2),
            "duration_s": (
                round(r.duration_seconds, 1) if r.duration_seconds is not None else None
            ),
        }
        for r in results
    ]
)
print(f"Total tokens across {len(results)} questions: {grand_total.total_tokens:,}\n")
summary_df

# %% [markdown]
# <a id="the-full-trace-one-question"></a>
#
# ## 一个问题的完整轨迹
#
# 通过本章共用的 `agent_observability` 辅助函数，逐阶段展示第一个问题的完整记录，不作截断：每个
# 研究智能体的查询、文档和理由；包含双方完整论据的辩论转录文本；以及监督者的协调过程，包括它标记的
# 分歧、执行的澄清搜索和返回的概率。所有内容都保存在 JSON 文件中，因此运行结束很久之后，仍可用
# `RunTrace.load` 从磁盘重建此视图。

# %%
r = results[0]
print(f"Question: {r.question.question}\n")
print(show_agents(r.agents))

# %%
print("Aggregation:")
if r.aggregation:
    print(f"  method: {r.aggregation.method}")
    print(f"  inputs: {r.aggregation.input_probabilities}")
    print(f"  raw mean: {r.aggregation.raw_probability:.4f}")
    print(f"  extremized: {r.aggregation.extremized_probability}")

# %% [markdown]
# <a id="debate"></a>
#
# ### 辩论

# %%
if r.debate:
    print(show_debate_transcript(r.debate))

# %%
if r.supervisor:
    print(show_supervisor(r.supervisor))

print("\n── Final ──")
print(f"  probability: {r.final_probability} ({r.status})")
print(f"  confidence:  {r.final_confidence:.2f}")
if r.duration_seconds is not None:
    print(f"  duration:    {r.duration_seconds:.1f}s")
else:
    print("  duration:    n/a (replayed from pinned trace)")

# %% [markdown]
# <a id="pipeline-flow-visualization"></a>
#
# ## 流水线流程可视化

# %%
for r in results:
    q_short = r.question.question[:50]
    phases = []

    if r.question.current_market_price is not None:
        phases.append(("Market", r.question.current_market_price))

    for a in r.agents:
        phases.append((a.agent_id, a.p_yes))

    if r.aggregation:
        phases.append(
            ("Aggregate", r.aggregation.extremized_probability or r.aggregation.raw_probability)
        )

    if r.debate and r.debate.bull_final_probability is not None:
        mid = (r.debate.bull_final_probability + r.debate.bear_final_probability) / 2
        phases.append(("Debate", mid))

    if r.supervisor and r.supervisor.p_yes is not None:
        phases.append(("Supervisor", r.supervisor.p_yes))

    phases.append(("Final", r.final_probability))

    print(f"\n{q_short}...")
    for name, p in phases:
        if p is None:
            print(f"  {name:<12s} abstained")
            continue
        bar = "█" * int(p * 40) + "░" * (40 - int(p * 40))
        print(f"  {name:<12s} {bar} {p:.2f}")

# %% [markdown]
# <a id="token-cost-analysis"></a>
#
# ## Token 成本分析

# %%
print("Usage from the captured run:")
print(f"  Questions: {len(results)}")
print(f"  Input tokens: {grand_total.input_tokens:,}")
print(f"  Output tokens: {grand_total.output_tokens:,}")
print("Replay makes no paid calls. Dollar cost depends on the recorded model and its pricing.")

# %% [markdown]
# <a id="state-persistence"></a>
#
# ## 状态持久化
#
# 完整轨迹会保留问题、截止日期、证据、模型消息、各组件输出、状态和可用用量信息。重放结果会复现
# 已保存的运行；它不会重新运行当前算法，也不会验证最终结果。

# %%
# 上方保存的完整 RunTrace 保留了证据、理由和实际模型输入/输出。
print(run_traces[0].to_json()[:1200])
print("Inspect the complete JSON in forecast_traces/ for the remaining messages and sources.")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **流水线的价值在于每个阶段都可检查，而不是每个阶段都能改善答案。** 四个阶段为错误预测提供
#    四个检查点。各阶段是否产生了改善，需要通过评分判断；评分则需要已解决的问题。
# 2. **覆盖决策需要门槛，门槛需要规则。** 监督者只有在明确声明高置信度时才能取代集成结果，中等
#    置信度时参与混合，低置信度时则不予采纳。若没有这一规则，单个模型的第二意见就会悄悄压过三位
#    智能体的证据。
# 3. **声明的置信度不等于测量得到的置信度。** 监督者自己的标签和流水线附加到最终概率上的数值都
#    是约定。它们可以排列结果，但不是估计值。
# 4. **应在一处声明所有会改变最终数值的常量。** 混合权重、相关性和覆盖阈值都会决定输出；如果
#    读者找不到这些参数，就无法评估流水线。
# 5. **逐阶段记录才是交付物。** 每个问题对应一个 JSON 文件，保存所有提示词、文档和中间概率，使预测
#    数月后仍可复核。
#
# **当前实现的已知局限。** 捕获时两个问题都尚未解决，因此本 Notebook 中的内容均无法评分，也不能据此
# 主张准确率。市场价格会传给每个研究智能体，因此流水线结果与市场价格的差异不是独立比较。混合权重
# 和置信度数值均为约定，本例没有实验表明四阶段输出优于三智能体均值。
#
# **下一步**：[`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb) 将构建此类流水线供人
# 采取行动前所需的评分规则、校准曲线和安全控制。
#
# **书中对应内容**：第 24.7 节介绍流水线架构，第 24.9 节讨论由此引出的生产环境考量。
