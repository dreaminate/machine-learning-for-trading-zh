"""多智能体预测流水线的数据模式。

使用普通数据类，不依赖 Pydantic，以保持教学代码透明且易于检查。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum, StrEnum
from uuid import uuid4

# ---------------------------------------------------------------------------
# 枚举
# ---------------------------------------------------------------------------


class Sentiment(StrEnum):
    """智能体对结果为 YES 的情绪判断。"""

    STRONGLY_BULLISH = "strongly_bullish"
    BULLISH = "bullish"
    NEUTRAL = "neutral"
    BEARISH = "bearish"
    STRONGLY_BEARISH = "strongly_bearish"


class EvidenceQuality(StrEnum):
    """研究中找到的证据质量。"""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


# ---------------------------------------------------------------------------
# Token 跟踪
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TokenUsage:
    """累计统计多次 LLM 调用的 token 数量。"""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


# ---------------------------------------------------------------------------
# 搜索结果
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SearchResult:
    """来自 Tavily 或模拟提供方的一条搜索结果。"""

    title: str
    url: str | None = None
    snippet: str | None = None
    published: str | None = None
    score: float | None = None


# ---------------------------------------------------------------------------
# 智能体轨迹和产物
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AgentTrace:
    """智能体 ReAct 循环中的一个步骤。"""

    step: int
    action: str  # "search" 或 "forecast"
    query: str | None = None
    results: list[SearchResult] = field(default_factory=list)
    llm_raw: str | None = None


@dataclass(slots=True)
class AgentForecastArtifact:
    """单个研究智能体运行的丰富输出。

    保存概率、相应的推理轨迹、启发式置信度和情绪元数据，以及用于成本跟踪的 token 用量。

    `status` 将给出概率的智能体与耗尽轮次、运行失败或拒绝作答的智能体区分开来。只有
    `accepted` 状态会包含 `p_yes`；其他状态都保留为 `None`，因为将回退值纳入均值，会让下游
    每个聚合结果都无依据地包含一个 0.5。
    """

    agent_id: str
    p_yes: float | None
    rationale: str
    traces: list[AgentTrace] = field(default_factory=list)
    status: str = "accepted"
    failure_reason: str | None = None
    messages: list[dict[str, str]] = field(default_factory=list)
    execution_mode: str = "unspecified"

    # 丰富输出字段
    confidence: float = 0.5
    sentiment: Sentiment = Sentiment.NEUTRAL
    key_findings: list[str] = field(default_factory=list)
    evidence_quality: EvidenceQuality = EvidenceQuality.MEDIUM
    uncertainties: list[str] = field(default_factory=list)

    # Token 用量
    token_usage: TokenUsage = field(default_factory=TokenUsage)

    # 搜索元数据
    search_queries_made: int = 0
    sources_consulted: int = 0


# ---------------------------------------------------------------------------
# 监督者
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SupervisorArtifact:
    """监督者协调阶段的输出。

    分为两个阶段：(1) 识别分歧并提出澄清查询；(2) 搜索，并根据置信度门槛完成最终处理或覆盖。
    """

    disagreements: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    search_results: dict[str, list[SearchResult]] = field(default_factory=dict)
    p_yes: float | None = None
    confidence: str | None = None  # "high" / "medium" / "low"
    rationale: str | None = None
    resolved_disagreements: list[str] = field(default_factory=list)
    unresolved_uncertainties: list[str] = field(default_factory=list)
    token_usage: TokenUsage = field(default_factory=TokenUsage)


# ---------------------------------------------------------------------------
# 辩论
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DebateRound:
    """一轮多头—空头辩论。"""

    round_number: int
    bull_argument: str
    bull_probability: float
    bear_argument: str
    bear_probability: float
    consensus_reached: bool = False
    bull_key_evidence: list[str] = field(default_factory=list)
    bear_key_evidence: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DebateArtifact:
    """完整辩论转录文本，并跟踪意见收敛情况。"""

    rounds: list[DebateRound] = field(default_factory=list)
    bull_final_probability: float | None = None
    bear_final_probability: float | None = None
    consensus_reached: bool = False
    early_termination: bool = False
    token_usage: TokenUsage = field(default_factory=TokenUsage)


# ---------------------------------------------------------------------------
# 聚合
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AggregationResult:
    """概率聚合的详细结果。"""

    method: str  # mean、median、neyman、neyman_weighted
    raw_probability: float
    extremized_probability: float | None = None
    extremization_factor: float | None = None
    input_probabilities: list[float] = field(default_factory=list)
    input_weights: list[float] = field(default_factory=list)
    effective_n: float | None = None


# ---------------------------------------------------------------------------
# 预测问题和结果
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ForecastQuestion:
    """带有结算数据的二元预测市场问题。"""

    question: str
    description: str = ""
    resolution_date: str = ""
    cutoff_date: str = ""
    current_market_price: float | None = None
    resolved_outcome: float | None = None  # 1.0 = YES，0.0 = NO
    outcome_sources: list[str] = field(default_factory=list)
    outcome_note: str = ""
    known_before_cutoff: bool = False
    market_price_provenance: str = "Unverified illustrative value"


@dataclass(slots=True)
class ForecastResult:
    """一次预测流水线运行的完整输出。"""

    question: ForecastQuestion

    # 智能体阶段
    agents: list[AgentForecastArtifact] = field(default_factory=list)

    # 聚合阶段
    aggregation: AggregationResult | None = None

    # 辩论阶段
    debate: DebateArtifact | None = None

    # 监督者阶段
    supervisor: SupervisorArtifact | None = None

    # 最终输出
    final_probability: float | None = None
    final_confidence: float = 0.5
    status: str = "accepted"
    failure_reason: str | None = None

    # 运行信息
    total_token_usage: TokenUsage = field(default_factory=TokenUsage)
    duration_seconds: float | None = None


# ---------------------------------------------------------------------------
# 智能体状态（用于 NB03 状态管理教学）
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class QualityGateResult:
    """单项质量门槛检查的结果。"""

    gate_name: str
    passed: bool
    reason: str
    details: dict = field(default_factory=dict)


@dataclass(slots=True)
class AgentState:
    """用于检查点/重放的显式智能体状态。

    保存智能体在运行特定时点已经确定的信息，并与 LLM 上下文窗口分开：问题及其截止日期、收集到的证据、
    收集这些证据时的工具调用、质量门槛判定，以及是否已完成综合。`to_json` / `from_json` 可以完整地
    序列化和恢复记录，从而支持继续运行，并以较低成本进行消融实验。
    """

    question: str = ""
    cutoff_date: str = ""
    run_id: str = field(default_factory=lambda: uuid4().hex[:12])
    evidence: list[dict] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    tool_trace: list[dict] = field(default_factory=list)
    quality_gates: list[QualityGateResult] = field(default_factory=list)
    synthesis_status: str = "pending"

    def to_json(self) -> str:
        """将状态序列化为 JSON，以便保存检查点。"""
        return json.dumps(asdict(self), indent=2, default=_json_default)

    @classmethod
    def from_json(cls, json_str: str) -> AgentState:
        """从 JSON 检查点恢复状态。"""
        data = json.loads(json_str)
        quality_gates = [QualityGateResult(**item) for item in data.get("quality_gates", [])]
        return cls(
            question=data.get("question", ""),
            cutoff_date=data.get("cutoff_date", ""),
            run_id=data.get("run_id", uuid4().hex[:12]),
            evidence=data.get("evidence", []),
            open_questions=data.get("open_questions", []),
            tool_trace=data.get("tool_trace", []),
            quality_gates=quality_gates,
            synthesis_status=data.get("synthesis_status", "pending"),
        )


# ---------------------------------------------------------------------------
# AgentState 的质量门槛
# ---------------------------------------------------------------------------


def parse_iso_date(value: str) -> date | None:
    """解析 ISO 日期；值缺失或格式错误时返回 None。"""
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def check_coverage_gate(
    state: AgentState,
    min_items: int = 3,
    required_types: list[str] | None = None,
) -> QualityGateResult:
    """检查证据是否涵盖所需类型，且达到最小数量。"""
    required_types = required_types or ["search_results", "base_rate"]
    present_types = {item["type"] for item in state.evidence}
    missing = set(required_types) - present_types

    if missing:
        return QualityGateResult(
            gate_name="coverage",
            passed=False,
            reason=f"Missing evidence types: {', '.join(sorted(missing))}",
            details={"required": required_types, "present": sorted(present_types)},
        )
    if len(state.evidence) < min_items:
        return QualityGateResult(
            gate_name="coverage",
            passed=False,
            reason=f"Only {len(state.evidence)} evidence items (need {min_items})",
            details={"count": len(state.evidence), "min_required": min_items},
        )
    return QualityGateResult(
        gate_name="coverage",
        passed=True,
        reason=f"{len(state.evidence)} items covering {len(present_types)} types",
        details={"count": len(state.evidence), "types": sorted(present_types)},
    )


def check_freshness_gate(
    state: AgentState,
    *,
    as_of: datetime,
    max_age_hours: int = 24,
) -> QualityGateResult:
    """检查所有证据的检索时间是否都在允许的新鲜度窗口内。"""
    stale_items = []

    for item in state.evidence:
        ts_str = item.get("timestamp", "")
        try:
            ts = datetime.fromisoformat(ts_str)
            age = as_of - ts
            if age < timedelta(0):
                stale_items.append({"type": item["type"], "age_hours": "future"})
            elif age > timedelta(hours=max_age_hours):
                stale_items.append(
                    {"type": item["type"], "age_hours": round(age.total_seconds() / 3600, 1)}
                )
        except (ValueError, TypeError):
            stale_items.append({"type": item["type"], "age_hours": "unknown"})

    if stale_items:
        return QualityGateResult(
            gate_name="freshness",
            passed=False,
            reason=f"{len(stale_items)} evidence items exceed {max_age_hours}h age limit",
            details={"stale_items": stale_items, "max_age_hours": max_age_hours},
        )
    return QualityGateResult(
        gate_name="freshness",
        passed=True,
        reason=f"All evidence within {max_age_hours}h window",
        details={"max_age_hours": max_age_hours, "item_count": len(state.evidence)},
    )


def check_consistency_gate(state: AgentState) -> QualityGateResult:
    """检查每条搜索结果是否有日期，且在截止日期前发布。"""
    issues = []
    cutoff = parse_iso_date(state.cutoff_date)
    if cutoff is None:
        return QualityGateResult(
            gate_name="consistency",
            passed=False,
            reason="Cutoff date is missing or invalid",
            details={"cutoff_date": state.cutoff_date},
        )

    for item in state.evidence:
        content = item.get("content", {})
        if isinstance(content, dict):
            for r in content.get("results", []):
                pub = r.get("published", "")
                if not pub:
                    issues.append(f"Missing publication date: '{r.get('title', '')[:50]}'")
                    continue
                published = parse_iso_date(pub)
                if published is None:
                    issues.append(f"Invalid publication date: '{r.get('title', '')[:50]}'")
                    continue
                if published >= cutoff:
                    issues.append(
                        f"Post-cutoff result: '{r.get('title', '')[:50]}' "
                        f"(published {published}, cutoff {cutoff})"
                    )

    if issues:
        return QualityGateResult(
            gate_name="consistency",
            passed=False,
            reason=f"{len(issues)} cutoff violations found",
            details={"issues": issues},
        )
    return QualityGateResult(
        gate_name="consistency",
        passed=True,
        reason="All result dates precede the cutoff",
        details={"checks_run": ["date_presence", "date_parse", "cutoff_enforcement"]},
    )


def run_quality_gates(state: AgentState, *, as_of: datetime) -> list[QualityGateResult]:
    """运行所有门槛，将结果保存在状态中并返回。"""
    gates = [
        check_coverage_gate(state),
        check_freshness_gate(state, as_of=as_of),
        check_consistency_gate(state),
    ]
    state.quality_gates = gates
    return gates


def _json_default(value: object) -> object:
    """用于序列化枚举和数据类的 JSON 钩子。"""
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
