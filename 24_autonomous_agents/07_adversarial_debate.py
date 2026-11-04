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
# <a id="bull-vs-bear-debate"></a>
#
# # 多头与空头辩论
#
# **Docker 镜像**：`ml4t`
#
# 存在分歧的面板比意见一致的面板更有用，而直接求均值会抹去分歧。**对抗式辩论**可以利用这种分歧：
# 让一个模型为“是”给出最有力的论据，让另一个模型为“否”给出最有力的论据，将双方论点交给对方，
# 并观察几轮后两者的差距如何变化。
#
# 差距本身就是全部输出。如果差距缩小，说明双方掌握了对方没有考虑的证据，辩论带来了均值无法提供的
# 信息。如果差距没有缩小，说明双方阅读了相同证据却得出相反结论，此时中点反映的是分歧范围，而非更
# 精确的预测。单一混合数值会让这两种情况看起来一模一样，因此本 Notebook 会先绘制变化轨迹，再计算
# 混合值。
#
# 差距缩小，本身只说明差距缩小了。双方可能交换了证据，也可能其中一方被说服而放弃正确立场，或双方
# 共享同一个错误。只有转录记录和来源才能区分这些情况；轨迹本身做不到，也不能证明辩论胜过求平均。
#
# **学习目标**：
# - 运行多轮辩论，让双方针对对方上一轮的立场进行回应。
# - 当双方差距达到规定范围时停止辩论，而不是固定运行若干轮。
# - 阅读差距轨迹，判断辩论是否产生了变化。
# - 按明确的权重将辩论中点并入聚合结果，并说明该权重体现了什么假设。
# - 根据面板分歧和差距判断辩论是否值得运行，而不是看必然会发生变化的混合值。
# - 说明要证明辩论能够改善预测，需要哪些证据：已解决结果，以及有辩论和无辩论的匹配运行；本
#   Notebook 两者都不具备。
#
# **书中对应内容**：第 24 章第 24.7 节（多智能体预测系统——辩论模式）
#
# **前置条件**：[`04_research_agent`](04_research_agent.ipynb)（智能体）、
# [`05_aggregation_math`](05_aggregation_math.ipynb)（聚合）、
# [`06_multi_agent_research`](06_multi_agent_research.ipynb)（运行预测面板）。
#
# **本例的问题，以及为什么它不同于 Notebook 06 中的问题。** 本 Notebook 对
# `CHAPTER_CONTESTED_QUESTION` 进行预测：*“美联储会在 2026 年加息吗？”*。对此问题，可信证据指向
# 两种可能，因此研究智能体给出了不同预测。 [`06_multi_agent_research`](06_multi_agent_research.ipynb)
# 使用的是 `CHAPTER_CLEAR_QUESTION`，证据指向同一方向，各智能体的预测也较为接近。两个 Notebook
# 中的智能体完全相同，区别只在问题；意见一致的面板没有可供辩论处理的分歧。
#
# 与 Notebook 06 相同，这些数值来自一次实时捕获，默认进行重放，因此表格、转录文本和图形在每台机器
# 上都相同；设置单元会报告所用提供方和捕获时间。设置 `RUN_LIVE = True` 并配置 `ANTHROPIC_API_KEY`
# 和 `TAVILY_API_KEY` 后，则会改为辩论当前问题，结果不会复现这些数值。

# %%
"""多头与空头辩论：对预测进行对抗式压力测试。"""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))


import matplotlib.pyplot as plt
import polars as pl
from agent_fixtures import get_chapter_contested_question
from agent_observability import (
    TRACES_DIR,
    RunTrace,
    merge_calls,
    replay_llm_calls,
    show_agents,
    show_debate_transcript,
    trace_llm,
)
from agent_pipeline import neyman_extremize, validate_probabilities
from agent_providers import ChatMessage, TokenUsage, create_llm_client
from agent_research import ResearchAgent, format_agent_summary, parse_json
from agent_schemas import AgentForecastArtifact, DebateArtifact, DebateRound
from agent_tools import create_search_client

from utils.style import show_with_alt

# %% tags=["parameters"]
# 默认的 RUN_LIVE=False 会重放下方指定的 2026-06-09 固定轨迹：Notebook 重新加载已保存的运行记录，
# 不发起 API 调用。若要实时辩论当前问题，请将 RUN_LIVE 设为 True（并配置 API 密钥）；该路径会生成
# 不同数值。
RUN_LIVE = False
PINNED_TRACE = "07_adversarial_debate_20260609T141631Z_cf1ad76cf379.json"

# 留空时会自动检测提供方（参见 NB06 的说明）；捕获记录使用了 claude-sonnet-4。
# LLM_PROVIDER="mock" 仅用于 CI 冒烟测试（实时路径）。
LLM_PROVIDER = ""
N_AGENTS = 3
DEBATE_ROUNDS = 3
CONSENSUS_THRESHOLD = 0.05
MAX_STEPS = 5

# 最终预测采纳辩论中点的比例。将它在此处声明，而不是直接写入混合公式，因为它是一项约定，并非拟合
# 得出的数值；读者可以修改它，这正是设计目的：0.3 使三次独立研究运行得到的聚合结果仍然占主导，
# 辩论只对其进行调整。
DEBATE_WEIGHT = 0.3

# %% [markdown]
# <a id="debate-prompts-bull"></a>
#
# ## 辩论提示词：多头
#
# 多头方主张提高“是”的概率。第一轮中，`{bear_section}` 为空，多头方看不到空头立场并独立论证。
# 后续轮次中，该占位符会包含空头方上一轮论点，多头方必须直接回应。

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
# <a id="debate-prompts-bear"></a>
#
# ## 辩论提示词：空头
#
# 空头方主张降低“是”的概率。每一轮都会将多头方的论点和概率插入模板，因此空头方始终回应多头方
# 的最新立场。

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
# <a id="single-round-driver"></a>
#
# ## 单轮辩论驱动函数
#
# 将每轮的“多头发言→空头回应→检查共识”提取为独立函数，可以让 DebateAgent 类保持精简。驱动函数
# 会发出两次 LLM 调用、分别解析，并返回一个 `DebateRound` 及该轮 token 用量。


# %%
def _run_debate_round(
    llm,
    round_num: int,
    question: str,
    agent_summaries: str,
    aggregate_p_yes: float,
    prev_bear_argument: str | None,
    prev_bear_probability: float | None,
    consensus_threshold: float,
    artifact: DebateArtifact,
) -> tuple[DebateRound, TokenUsage]:
    """运行一轮多头—空头辩论。返回 (DebateRound, round_token_usage)。"""
    round_tokens = TokenUsage()

    bear_section = ""
    if prev_bear_argument is not None:
        bear_section = (
            f"BEAR'S PREVIOUS ARGUMENT:\n{prev_bear_argument}\n"
            f"Bear's probability: {prev_bear_probability:.4f}\n\n"
            "You must directly address the Bear's points and explain "
            "why the probability should be higher."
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
    round_tokens = round_tokens + bull_tokens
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
    round_tokens = round_tokens + bear_tokens
    artifact.token_usage = artifact.token_usage + bear_tokens
    bear_parsed = parse_json(bear_raw)
    bear_argument = bear_parsed.get("argument", "")
    if isinstance(bear_parsed["p_yes"], bool):
        raise ValueError("Probability must be a number, not a boolean")
    bear_probability = float(bear_parsed["p_yes"])
    validate_probabilities([bear_probability])
    bear_evidence = [str(e) for e in bear_parsed.get("key_evidence", [])]

    consensus = abs(bull_p - bear_probability) < consensus_threshold
    debate_round = DebateRound(
        round_number=round_num,
        bull_argument=bull_argument,
        bull_probability=bull_p,
        bear_argument=bear_argument,
        bear_probability=bear_probability,
        consensus_reached=consensus,
        bull_key_evidence=bull_evidence,
        bear_key_evidence=bear_evidence,
    )
    return debate_round, round_tokens


# %% [markdown]
# <a id="the-debateagent-class"></a>
#
# ## DebateAgent 类
#
# 执行多轮多头/空头辩论。此类持有 LLM、轮次预算和共识阈值；`run()` 会通过上方驱动函数逐轮运行，
# 并汇总完整转录文本形成 `DebateArtifact`。


# %%
class DebateAgent:
    """围绕多头和空头立场开展结构化对抗辩论。"""

    def __init__(
        self,
        llm,
        max_rounds: int = 3,
        consensus_threshold: float = 0.05,
    ) -> None:
        self.llm = llm
        self.max_rounds = max_rounds
        self.consensus_threshold = consensus_threshold
        self.token_usage = TokenUsage()

    def run(
        self,
        question: str,
        agent_summaries: str,
        aggregate_p_yes: float,
    ) -> DebateArtifact:
        """运行辩论，返回包含完整转录文本的 DebateArtifact。"""
        self.token_usage = TokenUsage()
        self.artifact = DebateArtifact()
        rounds = self.artifact.rounds
        prev_bear_argument: str | None = None
        prev_bear_probability: float | None = None

        for round_num in range(1, self.max_rounds + 1):
            debate_round, round_tokens = _run_debate_round(
                self.llm,
                round_num,
                question,
                agent_summaries,
                aggregate_p_yes,
                prev_bear_argument,
                prev_bear_probability,
                self.consensus_threshold,
                self.artifact,
            )
            self.token_usage = self.token_usage + round_tokens
            rounds.append(debate_round)
            if debate_round.consensus_reached:
                break
            prev_bear_argument = debate_round.bear_argument
            prev_bear_probability = debate_round.bear_probability

        final_bull = rounds[-1].bull_probability if rounds else None
        final_bear = rounds[-1].bear_probability if rounds else None
        consensus_reached = rounds[-1].consensus_reached if rounds else False

        return DebateArtifact(
            rounds=rounds,
            bull_final_probability=final_bull,
            bear_final_probability=final_bear,
            consensus_reached=consensus_reached,
            early_termination=consensus_reached and len(rounds) < self.max_rounds,
            token_usage=self.token_usage,
        )


# %% [markdown]
# <a id="setup-run-research-agents"></a>
#
# ## 设置：运行研究智能体
#
# 先运行 [`06_multi_agent_research`](06_multi_agent_research.ipynb) 中的研究智能体，建立供辩论进行
# 压力测试的基线估计。这次会使用固定的争议问题，预计智能体之间会出现分歧。

# %%
artifacts: list[AgentForecastArtifact] = []

if RUN_LIVE:
    llm = create_llm_client(LLM_PROVIDER)
    search = create_search_client()
    question = get_chapter_contested_question()
    provider_name = llm.model_name

    # 运行 N 个智能体，每个智能体使用独立轨迹记录器，以便捕获每条提示词和每个原始回复，并按智能体归属。
    agent_tracers = []
    for i in range(N_AGENTS):
        tracer = trace_llm(llm, label=f"agent_{i}")
        agent = ResearchAgent(llm=tracer, search=search, agent_id=f"agent_{i}", max_steps=MAX_STEPS)
        artifacts.append(agent.run(question, market_price=None))
        agent_tracers.append(tracer)
else:
    # 重放：重新加载固定轨迹，并恢复智能体面板和辩论。
    pinned_run = RunTrace.load(TRACES_DIR / PINNED_TRACE)
    question = pinned_run.question_obj()
    provider_name = pinned_run.provider
    artifacts = pinned_run.agent_artifacts()

artifacts.sort(key=lambda a: a.agent_id)
forecast_artifacts = [a for a in artifacts if a.p_yes is not None]
if not forecast_artifacts:
    run = RunTrace.capture(
        notebook="07_adversarial_debate",
        provider=provider_name,
        question=question,
        agents=artifacts,
        status="abstained",
        llm_calls=merge_calls(*agent_tracers),
    )
    raise RuntimeError(f"All researchers abstained. Diagnostic trace: {run.save()}")
probs = [a.p_yes for a in forecast_artifacts]
aggregate = neyman_extremize(probs, base=0.5, correlation=0.3)

print(f"Mode:         {'LIVE' if RUN_LIVE else 'REPLAY (pinned 2026-06-09 trace)'}")
print(f"Provider:     {provider_name}")
print(f"Question:     {question.question}")
print(f"Market p_yes: {question.current_market_price}\n")
print("Pre-debate agent estimates:")
for a in artifacts:
    print(f"  {a.agent_id}: p_yes={a.p_yes}, confidence={a.confidence:.2f}")
print(f"\nAggregate (Neyman ρ=0.3): {aggregate.extremized_probability:.2f}")

# %% [markdown]
# <a id="where-the-agents-started"></a>
#
# ### 智能体的起始立场
#
# 辩论开始前，先展示每个研究智能体的完整捕获运行：每条查询、检索到的文档和未经截断的理由。这里
# 使用与 [`06_multi_agent_research`](06_multi_agent_research.ipynb) 相同的 `show_agents` 辅助函数。
# 各智能体带着已有分歧进入辩论，时间线会展示哪些证据使它们形成各自立场。

# %%
print(show_agents(artifacts))

# %% [markdown]
# <a id="running-the-debate"></a>
#
# ## 运行辩论
#
# `DebateAgent` 每轮都会发起真实 LLM 调用。多头和空头提示词都包含智能体摘要，以确保双方从相同的
# 证据基础开始论证。
#
# 双方辩手都以研究面板的聚合结果为参照，下方单元会从 `AggregationResult` 中读取该值。没有可聚合内容
# 时该字段为 `None`，此时应回退到普通均值。若用 `or` 判断，概率为零时也会触发回退，这是完全不同的
# 情况：`neyman_extremize` 目前不会返回零，因为它会将结果截断在单位区间内侧，但那是截断逻辑的
# 属性，而非字段本身的属性。显式检查 `None` 才能准确表达意图，不受后续截断逻辑变化影响。

# %%
agg_p = aggregate.extremized_probability or aggregate.raw_probability

if RUN_LIVE:
    agent_summaries = "\n\n---\n\n".join(format_agent_summary(a) for a in forecast_artifacts)
    debate_tracer = trace_llm(llm, label="debate")
    debate = DebateAgent(
        llm=debate_tracer,
        max_rounds=DEBATE_ROUNDS,
        consensus_threshold=CONSENSUS_THRESHOLD,
    )
    try:
        result = debate.run(
            question=question.question,
            agent_summaries=agent_summaries,
            aggregate_p_yes=agg_p,
        )
    except Exception as exc:
        failed_run = RunTrace.capture(
            notebook="07_adversarial_debate",
            provider=provider_name,
            question=question,
            agents=artifacts,
            aggregation=aggregate,
            debate=debate.artifact,
            status="failed",
            failure_reason=str(exc),
            execution_mode="live",
            llm_calls=merge_calls(*agent_tracers, debate_tracer),
        )
        failed_path = failed_run.save()
        raise RuntimeError(f"Debate failed: {exc}. Inspect {failed_path}") from exc
    debate_tokens = debate.token_usage.total_tokens
else:
    # 重放：下方所有单元都由已保存的辩论转录文本驱动。
    result = pinned_run.debate_obj()
    debate_tokens = result.token_usage.total_tokens

print(f"Debate completed: {len(result.rounds)} rounds")
print(f"Consensus reached: {result.consensus_reached}")
print(f"Bull final: {result.bull_final_probability:.2f}")
print(f"Bear final: {result.bear_final_probability:.2f}")
print(f"Debate tokens: {debate_tokens:,}")

# %% [markdown]
# <a id="round-by-round-analysis"></a>
#
# ## 逐轮分析

# %%
rounds_df = pl.DataFrame(
    [
        {
            "round": r.round_number,
            "bull": round(r.bull_probability, 3),
            "bear": round(r.bear_probability, 3),
            "gap": round(abs(r.bull_probability - r.bear_probability), 3),
            "consensus": r.consensus_reached,
        }
        for r in result.rounds
    ]
)
rounds_df

# %% [markdown]
# 表格展示辩论的轮廓，下方转录文本展示具体内容。`show_debate_transcript` 会完整打印每一轮双方的
# 论据及引用的关键证据，不作截断。表格只说明差距是否仍然存在；只有转录文本会说明双方各自依据什么
# 推理坚持立场。它相当于面板中的单智能体时间线。

# %%
print(show_debate_transcript(result))

# %% [markdown]
# <a id="the-gap-across-rounds"></a>
#
# ## 各轮之间的差距
#
# 一张图就能回答本 Notebook 的核心问题：对抗压力会缩小双方距离，还是让它们停留在原处？阴影带表示
# 分歧本身；点线表示任何一方发言前，研究智能体得到的聚合结果。

# %%
if len(result.rounds) >= 2:
    rounds_x = [r.round_number for r in result.rounds]
    bull_probs = [r.bull_probability for r in result.rounds]
    bear_probs = [r.bear_probability for r in result.rounds]
    midpoints = [(b + r) / 2 for b, r in zip(bull_probs, bear_probs, strict=False)]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rounds_x, bull_probs, "g^-", markersize=10, label="Bull", linewidth=2)
    ax.plot(rounds_x, bear_probs, "rv-", markersize=10, label="Bear", linewidth=2)
    ax.plot(rounds_x, midpoints, "ko--", markersize=6, label="Midpoint", alpha=0.6)

    ax.fill_between(rounds_x, bull_probs, bear_probs, alpha=0.15, color="gray")

    ax.axhline(
        agg_p,
        color="blue",
        linestyle=":",
        alpha=0.5,
        label=f"Pre-debate aggregate ({agg_p:.2f})",
    )

    ax.set_xlabel("Debate Round")
    ax.set_ylabel("Probability")
    ax.set_title("Bull-Bear Probability Trajectory")
    ax.legend(loc="best")
    y_min = min(bear_probs + bull_probs + [agg_p])
    y_max = max(bear_probs + bull_probs + [agg_p])
    pad = max(0.05, (y_max - y_min) * 0.15)
    ax.set_ylim(max(0.0, y_min - pad), min(1.0, y_max + pad))
    show_with_alt(
        fig,
        "Bull and bear probabilities, their midpoint and the initial aggregate are plotted across the retained debate rounds. Agreement does not establish forecasting accuracy.",
    )

# %% [markdown]
# 差距缩小是有成果的情况：双方在对方最有力的论点上让步，最终中点体现了研究智能体求平均无法得到的
# 调和结果。若差距宽度保持不变，就说明没有达成调和，无论双方是否都发生了移动——它们可以一同漂移，
# 使中点改变，却让分歧范围保持原样。
#
# 因此，单独看中点无法说明双方分歧有多大。只要中心位置相同，一对相距很远的预测和一对彼此接近的
# 预测就会有相同的中点。分歧体现在差距中，也就是阴影带所表示的内容；若只报告中点，就会掩盖问题
# 中有多少内容仍未确定。

# %% [markdown]
# <a id="folding-the-debate-back-in"></a>
#
# ## 将辩论结果纳入预测
#
# 辩论会产生一个中点。将其转换为预测时，需要决定相对于研究智能体的聚合结果应给予多少权重，但这
# 没有经拟合得出的答案：`DEBATE_WEIGHT` 是一项明确声明的约定。它设得较低，因为聚合结果基于三次
# 独立证据收集运行，而中点来自基于这些运行摘要的两条提示词，因此辩论只调整聚合结果，而不替代它。
#
# 以这种方式生成的数值，质量取决于其背后的辩论；下一节会在使用前检查这一点。

# %% [markdown]
# **解读**：图中展示了多头与空头差距随轮次的变化。意见一致只表明本次讨论中双方趋于收敛，不能
# 证明预测准确、证据质量可靠或置信度经过校准。捕获运行中三轮的差距都很大，因此没有达成共识更新。

# %% [markdown]
# <a id="post-debate-probability"></a>
#
# ## 辩论后的概率
#
# 下方的 70/30 混合是针对这场已保存辩论采用的示例聚合方法。它不是 AIA 论文中的规则，也没有用于
# 修复后的综合示例；若综合示例达成共识，则会采用辩论共识。

# %%
pre_debate = agg_p
debate_midpoint = (result.bull_final_probability + result.bear_final_probability) / 2

blended = (1 - DEBATE_WEIGHT) * pre_debate + DEBATE_WEIGHT * debate_midpoint

pct = f"{round((1 - DEBATE_WEIGHT) * 100)}/{round(DEBATE_WEIGHT * 100)}"
print(f"Pre-debate aggregate:  {pre_debate:.2f}")
print(f"Debate midpoint:       {debate_midpoint:.2f}")
print(f"Blended ({pct}):       {blended:.2f}")
print(f"Shift from debate:     {blended - pre_debate:+.2f}")

if result.consensus_reached:
    print("\nDebate reached consensus; accuracy remains untested.")
else:
    print("\nNo consensus was reached in this run.")

# %% [markdown]
# <a id="probability-changes-and-debate-cost"></a>
#
# ## 概率变化与辩论成本
#
# 下方单元报告辩论前的分歧程度，以及采用所选混合权重后的概率变化。这些是描述性诊断。准确性和增量
# 价值需要已解决结果，以及有辩论和无辩论的可比运行。

# %%
agent_range = max(probs) - min(probs)
debate_shift = abs(blended - pre_debate)

print(f"Agent disagreement: {agent_range:.2f} ({agent_range:.0%})")
print(f"Debate probability shift: {debate_shift:.2f} ({debate_shift:.0%})")

if agent_range > 0.15 and debate_shift > 0.03:
    print("→ High disagreement and a probability shift; accuracy is untested")
elif agent_range < 0.05:
    print("→ Agents already agreed; examine whether debate adds evidence")
else:
    print("→ A small probability shift under this blend")

# %% [markdown]
# <a id="persisting-the-full-run-trace"></a>
#
# ## 持久化完整运行轨迹
#
# 这里保存的记录与面板 Notebook 相同，但覆盖了两个阶段。`RunTrace` 会将问题、研究智能体产物、完整
# 辩论转录文本，以及每次研究和辩论调用的模型原始对话（由各智能体和辩论各自的 `TracingLLMClient`
# 捕获）打包为 `forecast_traces/` 下的一个 JSON 记录。重新加载后即可逐轮准确重放每个辩手看到的
# 内容及其回复。

# %%
if RUN_LIVE:
    llm_calls = merge_calls(*agent_tracers, debate_tracer)
    run = RunTrace.capture(
        notebook="07_adversarial_debate",
        provider=provider_name,
        question=question,
        params={
            "n_agents": N_AGENTS,
            "debate_rounds": DEBATE_ROUNDS,
            "consensus_threshold": CONSENSUS_THRESHOLD,
            "max_steps": MAX_STEPS,
        },
        agents=artifacts,
        aggregation=aggregate,
        debate=result,
        final_probability=blended,
        notes="Bull/bear debate on the pinned contested question.",
        llm_calls=llm_calls,
    )
    trace_path = run.save()
    print(
        f"Saved {len(run.llm_calls)} model calls "
        f"({run.total_tokens():,} tokens) → {trace_path.relative_to(trace_path.parents[1])}"
    )
else:
    # 重放：报告加载的固定轨迹，而不是写入新文件。
    llm_calls = pinned_run.call_log()
    run = pinned_run
    trace_path = TRACES_DIR / PINNED_TRACE
    print(
        f"Replayed {len(run.llm_calls)} model calls "
        f"({run.total_tokens():,} tokens) from {trace_path.name}"
    )

# %% [markdown]
# <a id="replaying-the-debate-calls"></a>
#
# ## 重放辩论调用
#
# 这是辩论的原始审计视图：展示每条多头和空头提示词，包括每轮反馈给对方的上一轮论点，以及辩手返回
# 的未经截断的 JSON。上方转录文本和变化轨迹图都由这些回复直接生成。

# %%
debate_calls = [c for c in llm_calls if c.label == "debate"]
print(replay_llm_calls(debate_calls, content_chars=700))

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **辩论首先是诊断工具，其次才是聚合工具。** 差距是否缩小能揭示均值无法表达的信息：差距缩小
#    表示分歧来自信息差，一方掌握了另一方未考虑的证据；差距维持则表示双方读取相同证据却得出不同
#    结论。只有前一种情况才支持更新预测。
# 2. **中点不变本身也是结果。** 将未改变的中点混入聚合结果，会生成一个看似更新、实际并未更新的数值；
#    这不如并列报告聚合结果和仍然存在的差距。
# 3. **对抗角色是提示词，而非机制。** 两位辩手是同一个模型，只是被要求依据相同证据为相反立场辩护，
#    因此差距缩小反映的是两条提示词的收敛，而不是两位分析师互相说服。这是一种低成本压力测试，
#    不是独立的第二意见。
# 4. **应根据差距而非轮次数终止。** 双方一旦进入共识阈值，就没有必要继续争论；每多运行一轮都要付费。
# 5. **只有面板本身存在分歧时，辩论才值得付出成本。** 在意见一致的面板上运行辩论，只是在花 token
#    确认已有共识。
#
# **当前实现的已知局限。** 一次捕获、一个问题、三轮辩论：没有任何证据能证明下一次差距还会如此变化。
# 多头和空头看到的是智能体摘要，而非底层证据，因此无法核查对方提出的主张。混合权重是声明的约定，
# 不是拟合参数；也没有任何评分证明混合预测优于其所调整的聚合结果。
#
# **下一步**：[`08_forecasting_pipeline`](08_forecasting_pipeline.ipynb) 将研究、聚合、辩论和监督者
# 阶段连接成一条可运行的流水线。
#
# **书中对应内容**：第 24.7 节结合 Bridgewater 的 AIA 系统和预测市场设计讨论辩论模式。
