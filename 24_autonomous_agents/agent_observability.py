"""智能体可观测性：完整轨迹捕获、持久化和重放。

只有能够查看自主智能体做过什么，才能信任它们。本模块为预测 Notebook 中的每次运行提供一份统一、
可审计的记录，包括问题、智能体收到的每条提示词、每个模型原始回复、每条搜索查询及其返回文档，
以及最终生成的结构化预测。

该模块由三个彼此独立的部分组成：

1. ``TracingLLMClient`` 可以包装*任意* ``LLMClient`` 并记录每次调用——包括发送的准确消息和返回的
   原始文本——无需修改智能体代码。由于本章的所有智能体（研究、辩论、监督者）都通过相同的
   ``complete_with_usage`` 接口调用模型，只需包装客户端即可完整捕获对话。

2. ``RunTrace`` 将问题、结构化产物和模型原始输入/输出打包为一个对象，可序列化为 JSON（``save``）并
   重新加载（``load``）。该文件是时点运行的持久化、可重放记录——当审阅者要求“准确展示智能体看到
   和说出的内容”时，就可以提供此文件。

3. ``show_*`` 渲染器会将内存中的产物（或重新加载的轨迹）转换为整洁、不截断且按时间排序的内容，
   供读者跟踪每个智能体如何逐步运行。

捕获的 JSON 保存在 ``forecast_traces/`` 中（已添加到 Git 忽略列表，重新运行 Notebook 时会重新生成），
与 ``operator_artifacts/`` 的约定一致。
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import textwrap
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent_providers import ChatMessage, LLMClient
from agent_schemas import (
    AgentForecastArtifact,
    AgentTrace,
    AggregationResult,
    DebateArtifact,
    DebateRound,
    EvidenceQuality,
    ForecastQuestion,
    ForecastResult,
    SearchResult,
    Sentiment,
    SupervisorArtifact,
    TokenUsage,
)

# 本模块位于 ``notebooks/utils/``，而固定轨迹夹具与 Notebook 一起放在 ``notebooks/forecast_traces/``，
# 因此路径需要从包目录向上解析一级。
TRACES_DIR = Path(__file__).resolve().parent / "forecast_traces"

# 进程级单调计数器，用于在合并由*不同*轨迹记录器捕获的调用时（例如 NB06 中每个智能体线程各一个），
# 恢复真实时间顺序。``itertools.count`` 在线程间并非原子操作，因此使用锁保护。
_SEQ = itertools.count()
_SEQ_LOCK = threading.Lock()


def _next_seq() -> int:
    with _SEQ_LOCK:
        return next(_SEQ)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# 序列化辅助函数
# ---------------------------------------------------------------------------


def to_serializable(obj: Any) -> Any:
    """递归地将数据类、枚举和容器转换为 JSON 安全类型。"""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_serializable(dataclasses.asdict(obj))
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# LLM 调用捕获
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LLMCall:
    """一次模型调用：记录发送的所有内容和返回的所有内容。"""

    seq: int
    label: str
    model: str
    json_mode: bool
    messages: list[dict[str, str]]  # 完整提示词：[ {"role", "content"}, ...]
    response: str  # 未截断的模型原始输出
    input_tokens: int
    output_tokens: int
    total_tokens: int
    timestamp: str


class TracingLLMClient:
    """包装任意 ``LLMClient`` 并记录每次调用。

    可直接替换被包装的客户端——实现相同的 ``LLMClient`` 协议（``model_name``、``complete``、
    ``complete_with_usage``），并将请求转发给内部客户端。每次完成调用时都会追加一条 ``LLMCall`` 记录。

    线程安全：在 CPython GIL 下，``list.append`` 是原子操作，且序列计数器带有锁，因此单个记录器
    可以在线程间共享。实际使用时（例如 NB06 的 ``ThreadPoolExecutor``），更清晰的做法是为每个智能体
    分配独立且具有不同 ``label`` 的记录器，然后通过 :func:`merge_calls` 合并调用，以便每项调用都
    能归属到实际发起它的智能体。
    """

    def __init__(self, inner: LLMClient, label: str = "") -> None:
        self._inner = inner
        self.label = label
        self.calls: list[LLMCall] = []

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    def complete(self, messages: list[ChatMessage], json_mode: bool = False) -> str:
        text, _ = self.complete_with_usage(messages, json_mode)
        return text

    def complete_with_usage(self, messages: list[ChatMessage], json_mode: bool = False):
        text, usage = self._inner.complete_with_usage(messages, json_mode)
        self.calls.append(
            LLMCall(
                seq=_next_seq(),
                label=self.label,
                model=self._inner.model_name,
                json_mode=json_mode,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                response=text,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                total_tokens=usage.total_tokens,
                timestamp=_now_iso(),
            )
        )
        return text, usage


def trace_llm(inner: LLMClient, label: str = "") -> TracingLLMClient:
    """便捷构造函数：``llm = trace_llm(create_llm_client(...))``。"""
    return TracingLLMClient(inner, label=label)


def merge_calls(*sources: TracingLLMClient | list[LLMCall]) -> list[LLMCall]:
    """将多个轨迹记录器的调用日志合并为一个按时间排序的列表。"""
    calls: list[LLMCall] = []
    for src in sources:
        calls.extend(src.calls if isinstance(src, TracingLLMClient) else src)
    return sorted(calls, key=lambda c: c.seq)


# ---------------------------------------------------------------------------
# 运行轨迹：持久化、可重放的记录
# ---------------------------------------------------------------------------


@dataclass
class RunTrace:
    """一次预测运行的完整可序列化记录。

    将结构化产物（运行产生的内容）和模型原始输入/输出（发送和返回的内容）一同保存，以便实时提供方
    更新之后仍可检查、重放和分析运行过程。
    """

    notebook: str
    provider: str
    question: dict[str, Any] | None = None
    params: dict[str, Any] = field(default_factory=dict)

    # 结构化产物（可以仅包含其中一部分）
    agents: list[dict[str, Any]] = field(default_factory=list)
    aggregation: dict[str, Any] | None = None
    debate: dict[str, Any] | None = None
    supervisor: dict[str, Any] | None = None
    final_probability: float | None = None
    final_confidence: float | None = None
    status: str = "legacy_capture"
    failure_reason: str | None = None
    execution_mode: str = "legacy_capture"
    duration_seconds: float | None = None

    # 按时间排序的模型原始对话
    llm_calls: list[dict[str, Any]] = field(default_factory=list)

    notes: str = ""
    created_at: str = field(default_factory=_now_iso)
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])

    @classmethod
    def capture(
        cls,
        *,
        notebook: str,
        provider: str,
        question: ForecastQuestion | None = None,
        params: dict[str, Any] | None = None,
        agents: list[AgentForecastArtifact] | None = None,
        aggregation: Any = None,
        debate: DebateArtifact | None = None,
        supervisor: SupervisorArtifact | None = None,
        final_probability: float | None = None,
        final_confidence: float | None = None,
        llm_calls: list[LLMCall] | None = None,
        notes: str = "",
        status: str = "legacy_capture",
        failure_reason: str | None = None,
        execution_mode: str | None = None,
        duration_seconds: float | None = None,
    ) -> RunTrace:
        """根据内存中的产物和捕获的调用日志构建 RunTrace。"""
        return cls(
            notebook=notebook,
            provider=provider,
            question=to_serializable(question) if question is not None else None,
            params=params or {},
            agents=[to_serializable(a) for a in (agents or [])],
            aggregation=to_serializable(aggregation) if aggregation is not None else None,
            debate=to_serializable(debate) if debate is not None else None,
            supervisor=to_serializable(supervisor) if supervisor is not None else None,
            final_probability=final_probability,
            final_confidence=final_confidence,
            llm_calls=[to_serializable(c) for c in (llm_calls or [])],
            notes=notes,
            status=status,
            failure_reason=failure_reason,
            execution_mode=execution_mode
            or (
                "synthetic"
                if any(a.execution_mode == "synthetic" for a in (agents or []))
                else "live"
                if any(a.execution_mode == "live" for a in (agents or []))
                else "legacy_capture"
            ),
            duration_seconds=duration_seconds,
        )

    @classmethod
    def from_result(
        cls,
        result: ForecastResult,
        *,
        notebook: str,
        provider: str,
        params: dict[str, Any] | None = None,
        llm_calls: list[LLMCall] | None = None,
        notes: str = "",
    ) -> RunTrace:
        """根据完整流水线 ``ForecastResult`` 构建 RunTrace（NB08）。"""
        return cls.capture(
            notebook=notebook,
            provider=provider,
            question=result.question,
            params=params,
            agents=result.agents,
            aggregation=result.aggregation,
            debate=result.debate,
            supervisor=result.supervisor,
            final_probability=result.final_probability,
            final_confidence=result.final_confidence,
            llm_calls=llm_calls,
            notes=notes,
            status=result.status,
            failure_reason=result.failure_reason,
            duration_seconds=result.duration_seconds,
        )

    def to_json(self) -> str:
        return json.dumps(to_serializable(self), indent=2, default=str, allow_nan=False)

    def save(self, directory: Path | str = TRACES_DIR) -> Path:
        """将轨迹写入 ``<notebook>_<timestamp>_<run_id>.json``。"""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = self.created_at.replace(":", "").replace("-", "").replace("+0000", "Z")
        path = directory / f"{self.notebook}_{stamp}_{self.run_id}.json"
        payload = self.to_json()
        temporary = path.with_suffix(".tmp")
        try:
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    @classmethod
    def load(cls, path: Path | str) -> RunTrace:
        """从磁盘重新加载轨迹，以供重放/分析。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def call_log(self) -> list[LLMCall]:
        """根据已保存的字典重建 ``LLMCall`` 对象（用于重放）。"""
        return [LLMCall(**c) for c in self.llm_calls]

    def total_tokens(self) -> int:
        return sum(c.get("total_tokens", 0) for c in self.llm_calls)

    # -- 重新恢复：已存字典 → 类型化产物 -----------------------
    # ``load`` 会将 ``agents``/``aggregation``/``debate``/``supervisor`` 作为普通字典返回
    #（JSON 中没有数据类）。Notebook 显示单元需要与实时运行生成的类型化对象相同，因此这些方法会重建对象。
    # 这使重放可以直接替代实时运行：下游单元无法区分产物来自模型还是磁盘。

    def question_obj(self) -> ForecastQuestion | None:
        """根据已保存的字典重建 ``ForecastQuestion``。"""
        return _rehydrate_question(self.question)

    def agent_artifacts(self) -> list[AgentForecastArtifact]:
        """根据已保存的字典重建 ``AgentForecastArtifact`` 列表。"""
        return [_rehydrate_agent(a) for a in self.agents]

    def aggregation_obj(self) -> AggregationResult | None:
        """根据已保存的字典重建 ``AggregationResult``。"""
        return AggregationResult(**self.aggregation) if self.aggregation else None

    def debate_obj(self) -> DebateArtifact | None:
        """根据已保存的字典重建 ``DebateArtifact``。"""
        return _rehydrate_debate(self.debate)

    def supervisor_obj(self) -> SupervisorArtifact | None:
        """根据已保存的字典重建 ``SupervisorArtifact``。"""
        return _rehydrate_supervisor(self.supervisor)

    def forecast_result(self) -> ForecastResult:
        """根据轨迹重建完整 ``ForecastResult``（NB08 流水线）。

        旧记录缺少耗时和状态，这些信息仍不可用，或会明确标记为旧版。Token 总数来自已保存的各阶段用量。
        """
        agents = self.agent_artifacts()
        debate = self.debate_obj()
        supervisor = self.supervisor_obj()
        total = TokenUsage()
        for a in agents:
            total = total + a.token_usage
        if debate is not None:
            total = total + debate.token_usage
        if supervisor is not None:
            total = total + supervisor.token_usage
        question = self.question_obj()
        return ForecastResult(
            question=question if question is not None else ForecastQuestion(question=""),
            agents=agents,
            aggregation=self.aggregation_obj(),
            debate=debate,
            supervisor=supervisor,
            final_probability=self.final_probability,
            final_confidence=self.final_confidence if self.final_confidence is not None else 0.5,
            total_token_usage=total,
            status=self.status,
            failure_reason=self.failure_reason,
            duration_seconds=self.duration_seconds,
        )


# ---------------------------------------------------------------------------
# 适用于版本控制的精简处理
# ---------------------------------------------------------------------------


def _trim(text: Any, limit: int) -> Any:
    """将自由文本正文截断至 ``limit`` 个字符并添加省略号；非字符串值直接返回。"""
    if isinstance(text, str) and len(text) > limit:
        return text[:limit].rstrip() + "…"
    return text


def sanitize_trace_for_commit(
    data: dict[str, Any],
    *,
    snippet_chars: int = 280,
    content_chars: int = 800,
) -> dict[str, Any]:
    """返回为版本控制精简后的已加载轨迹字典副本。

    固定轨迹会随代码库提交，以确保本章可以确定性重放，但其中嵌入了第三方网页搜索摘要（Tavily）和
    模型原始对话。本函数只将这些自由文本正文——搜索结果摘要和 ``llm_calls`` 的提示词/回复内容——
    截断至 Notebook 显示单元实际呈现的长度。所有显示单元依赖的内容都逐字保留：结构化预测、辩论论据、
    监督者理由、结果标题/URL/日期，以及所有 token 计数。默认值可确保渲染输出不变（时间线最多显示
    ``snippet_chars`` 字符，``replay_llm_calls`` 最多显示 700 个字符）。
    """
    d = json.loads(json.dumps(data))  # 深拷贝，并确保输入/输出都是 JSON 安全类型
    for agent in d.get("agents", []):
        for trace in agent.get("traces", []):
            for result in trace.get("results", []):
                result["snippet"] = _trim(result.get("snippet"), snippet_chars)
    supervisor = d.get("supervisor")
    if supervisor:
        for results in (supervisor.get("search_results") or {}).values():
            for result in results:
                result["snippet"] = _trim(result.get("snippet"), snippet_chars)
    for call in d.get("llm_calls", []):
        for message in call.get("messages", []):
            message["content"] = _trim(message.get("content"), content_chars)
        call["response"] = _trim(call.get("response"), content_chars)
    return d


# ---------------------------------------------------------------------------
# 恢复辅助函数（JSON 字典 → 类型化模式对象）
# ---------------------------------------------------------------------------


def _rehydrate_tokens(d: dict[str, Any] | None) -> TokenUsage:
    return TokenUsage(**d) if d else TokenUsage()


def _rehydrate_search_result(d: dict[str, Any]) -> SearchResult:
    fields = {f.name for f in dataclasses.fields(SearchResult)}
    return SearchResult(**{k: v for k, v in d.items() if k in fields})


def _rehydrate_trace(d: dict[str, Any]) -> AgentTrace:
    return AgentTrace(
        step=d["step"],
        action=d["action"],
        query=d.get("query"),
        results=[_rehydrate_search_result(r) for r in d.get("results", [])],
        llm_raw=d.get("llm_raw"),
    )


def _rehydrate_agent(d: dict[str, Any]) -> AgentForecastArtifact:
    return AgentForecastArtifact(
        agent_id=d["agent_id"],
        p_yes=d["p_yes"],
        rationale=d.get("rationale", ""),
        traces=[_rehydrate_trace(t) for t in d.get("traces", [])],
        status=d.get("status", "legacy_capture"),
        failure_reason=d.get("failure_reason"),
        messages=d.get("messages", []),
        execution_mode=d.get("execution_mode", "legacy_capture"),
        confidence=d.get("confidence", 0.5),
        sentiment=Sentiment(d.get("sentiment", "neutral")),
        key_findings=list(d.get("key_findings", [])),
        evidence_quality=EvidenceQuality(d.get("evidence_quality", "medium")),
        uncertainties=list(d.get("uncertainties", [])),
        token_usage=_rehydrate_tokens(d.get("token_usage")),
        search_queries_made=d.get("search_queries_made", 0),
        sources_consulted=d.get("sources_consulted", 0),
    )


def _rehydrate_question(d: dict[str, Any] | None) -> ForecastQuestion | None:
    if not d:
        return None
    fields = {f.name for f in dataclasses.fields(ForecastQuestion)}
    return ForecastQuestion(**{k: v for k, v in d.items() if k in fields})


def _rehydrate_debate(d: dict[str, Any] | None) -> DebateArtifact | None:
    if not d:
        return None
    return DebateArtifact(
        rounds=[DebateRound(**r) for r in d.get("rounds", [])],
        bull_final_probability=d.get("bull_final_probability"),
        bear_final_probability=d.get("bear_final_probability"),
        consensus_reached=d.get("consensus_reached", False),
        early_termination=d.get("early_termination", False),
        token_usage=_rehydrate_tokens(d.get("token_usage")),
    )


def _rehydrate_supervisor(d: dict[str, Any] | None) -> SupervisorArtifact | None:
    if not d:
        return None
    search_results = {
        q: [_rehydrate_search_result(r) for r in results]
        for q, results in (d.get("search_results") or {}).items()
    }
    return SupervisorArtifact(
        disagreements=list(d.get("disagreements", [])),
        queries=list(d.get("queries", [])),
        search_results=search_results,
        p_yes=d.get("p_yes"),
        confidence=d.get("confidence"),
        rationale=d.get("rationale"),
        resolved_disagreements=list(d.get("resolved_disagreements", [])),
        unresolved_uncertainties=list(d.get("unresolved_uncertainties", [])),
        token_usage=_rehydrate_tokens(d.get("token_usage")),
    )


# ---------------------------------------------------------------------------
# 显示/重放渲染器
# ---------------------------------------------------------------------------

_WIDTH = 78


def _rule(char: str = "=") -> str:
    return char * _WIDTH


def _wrap(text: str, indent: str = "    ", width: int = _WIDTH) -> str:
    text = (text or "").strip()
    if not text:
        return f"{indent}(none)"
    out: list[str] = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        out.append(
            textwrap.fill(
                para,
                width=width,
                initial_indent=indent,
                subsequent_indent=indent,
            )
        )
    return "\n".join(out)


def show_agent_timeline(
    artifact: AgentForecastArtifact,
    *,
    snippet_chars: int = 280,
) -> str:
    """将单个智能体的运行渲染为按时间排列、未经截断的时间线。

    依次展示每一步：每条搜索查询、返回的文档（标题、日期、URL 和正文摘要）、智能体动作，以及最后的
    完整理由、关键发现和不确定性。通过此单智能体视图，可以快速了解“该智能体如何逐步运行”。
    """
    probability = "n/a" if artifact.p_yes is None else f"{artifact.p_yes:.2f}"
    lines = [
        _rule("="),
        f"  {artifact.agent_id.upper()}  ·  p_yes={probability}  status={artifact.status}  "
        f"confidence={artifact.confidence:.2f}  "
        f"sentiment={artifact.sentiment.value}  "
        f"evidence={artifact.evidence_quality.value}",
        f"  searches={artifact.search_queries_made}  "
        f"sources={artifact.sources_consulted}  "
        f"tokens={artifact.token_usage.total_tokens:,}",
        _rule("="),
    ]
    for t in artifact.traces:
        if t.action == "search":
            lines.append(f'  Step {t.step} · SEARCH  "{t.query}"')
            for i, r in enumerate(t.results, 1):
                date = r.published or "?"
                lines.append(f"      {i}. [{date}] {r.title}")
                if r.url:
                    lines.append(f"         {r.url}")
                if r.snippet:
                    snip = r.snippet.strip().replace("\n", " ")
                    if len(snip) > snippet_chars:
                        snip = snip[:snippet_chars].rstrip() + "…"
                    lines.append(_wrap(snip, indent="         "))
        elif t.action == "forecast":
            lines.append(f"  Step {t.step} · FORECAST → p_yes={probability}")
        else:
            lines.append(f"  Step {t.step} · {t.action.upper()}")
    lines.append("")
    lines.append("  Rationale:")
    lines.append(_wrap(artifact.rationale, indent="    "))
    if artifact.key_findings:
        lines.append("  Key findings:")
        for i, f in enumerate(artifact.key_findings, 1):
            lines.append(_wrap(f"{i}. {f}", indent="    "))
    if artifact.uncertainties:
        lines.append("  Uncertainties:")
        for u in artifact.uncertainties:
            lines.append(_wrap(f"- {u}", indent="    "))
    return "\n".join(lines)


def show_agents(artifacts: list[AgentForecastArtifact], **kwargs: Any) -> str:
    """按 agent_id 顺序展示面板中每个智能体的时间线。"""
    ordered = sorted(artifacts, key=lambda a: a.agent_id)
    return "\n\n".join(show_agent_timeline(a, **kwargs) for a in ordered)


def show_debate_transcript(debate: DebateArtifact, *, show_evidence: bool = True) -> str:
    """逐轮渲染完整的多头/空头辩论，不作截断。

    每轮都会展示双方完整论据、引用的关键证据、对应概率，以及双方差距——使读者不仅能看出差距是否仍然
    存在，也能了解双方各自为何坚持立场。
    """
    lines = [
        _rule("="),
        f"  DEBATE  ·  {len(debate.rounds)} round(s)  ·  "
        f"consensus={'yes' if debate.consensus_reached else 'no'}  ·  "
        f"tokens={debate.token_usage.total_tokens:,}",
        _rule("="),
    ]
    for r in debate.rounds:
        gap = abs(r.bull_probability - r.bear_probability)
        lines.append("")
        lines.append(
            f"  ── Round {r.round_number} ──  "
            f"bull={r.bull_probability:.2f}  bear={r.bear_probability:.2f}  "
            f"gap={gap:.2f}  "
            f"consensus={'yes' if r.consensus_reached else 'no'}"
        )
        lines.append(f"  BULL (p={r.bull_probability:.2f}):")
        lines.append(_wrap(r.bull_argument, indent="    "))
        if show_evidence and getattr(r, "bull_key_evidence", None):
            lines.append("    evidence:")
            for e in r.bull_key_evidence:
                lines.append(_wrap(f"- {e}", indent="      "))
        lines.append(f"  BEAR (p={r.bear_probability:.2f}):")
        lines.append(_wrap(r.bear_argument, indent="    "))
        if show_evidence and getattr(r, "bear_key_evidence", None):
            lines.append("    evidence:")
            for e in r.bear_key_evidence:
                lines.append(_wrap(f"- {e}", indent="      "))
    return "\n".join(lines)


def show_supervisor(supervisor: SupervisorArtifact) -> str:
    """渲染监督者阶段：分歧、后续搜索和结论。"""
    lines = [
        _rule("="),
        f"  SUPERVISOR  ·  p_yes={supervisor.p_yes}  "
        f"confidence={supervisor.confidence}  ·  "
        f"tokens={supervisor.token_usage.total_tokens:,}",
        _rule("="),
    ]
    lines.append("  Disagreements identified:")
    for d in supervisor.disagreements or ["(none)"]:
        lines.append(_wrap(f"- {d}", indent="    "))
    lines.append("  Clarifying searches:")
    for q in supervisor.queries or ["(none)"]:
        lines.append(f'    · "{q}"')
        for i, r in enumerate(supervisor.search_results.get(q, []), 1):
            lines.append(f"        {i}. [{r.published or '?'}] {r.title}")
    lines.append("  Final rationale:")
    lines.append(_wrap(supervisor.rationale or "", indent="    "))
    return "\n".join(lines)


def replay_llm_calls(
    calls: list[LLMCall],
    *,
    content_chars: int | None = None,
) -> str:
    """按时间顺序重放模型原始对话。

    这是最低层级的审计视图：逐条调用展示模型收到的准确提示词（包括每条消息）及返回的原始文本。可通过
    ``content_chars`` 限制过长消息的长度；设为 ``None`` 则展示完整的可重放记录。
    """

    def _clip(text: str) -> str:
        text = text or ""
        if content_chars is not None and len(text) > content_chars:
            return text[:content_chars].rstrip() + "…"
        return text

    lines: list[str] = []
    for c in sorted(calls, key=lambda x: x.seq):
        lines.append(_rule("="))
        tag = f" [{c.label}]" if c.label else ""
        lines.append(
            f"  CALL #{c.seq}{tag}  ·  {c.model}  ·  "
            f"json_mode={c.json_mode}  ·  "
            f"tokens in/out={c.input_tokens}/{c.output_tokens}"
        )
        lines.append(_rule("-"))
        for m in c.messages:
            lines.append(f"  ▸ {m['role'].upper()}:")
            lines.append(_wrap(_clip(m["content"]), indent="      "))
        lines.append("  ◂ RESPONSE:")
        lines.append(_wrap(_clip(c.response), indent="      "))
        lines.append("")
    return "\n".join(lines)
