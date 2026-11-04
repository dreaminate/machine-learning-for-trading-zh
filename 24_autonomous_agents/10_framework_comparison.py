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
# <a id="framework-comparison-native-sdk-vs-crewai-vs-langgraph"></a>
#
# # 框架比较：原生 SDK、CrewAI 与 LangGraph
#
# **Docker 镜像**：`ml4t`
#
# Notebook 04 至 08 的流水线完全通过普通 Python 类构建，没有使用编排框架。这样能让每次转换都可见、
# 每项产物都可检查，但也要求读者手动编写编排逻辑。智能体框架生态提供了其他选择，代价是需要采用
# 框架自身的约定，同时可自动完成部分工作。
#
# 本 Notebook 用三种风格表达相同的四阶段预测流程，但只有其中两种可以进行比较：
#
# 1. **原生 Python SDK**：直接组合本章的 `ResearchAgent` / `DebateAgent` / `SupervisorAgent` 类，
#    结构与 [`08_forecasting_pipeline`](08_forecasting_pipeline.ipynb) 中的 `AIAForecaster` 相同。
# 2. **LangGraph**：使用带类型状态的 `StateGraph` 表示流水线，其中四个节点会委托给原生版本使用的
#    相同专业类。原生版本与 LangGraph 调用相同的研究、聚合、辩论和监督者函数，因此两者的区别只在
#    编排方式，与证据接受规则无关。
# 3. **CrewAI**：这是**配置草图**，不是实际运行。代码展示了 CrewAI 的基本构件（`Agent`、`Task`、
#    `Crew`）通常如何编写，但不会在此执行。早期版本为此变体报告了固定概率，却没有对应捕获记录；
#    无法检查的数值比没有数值更糟，因此已移除，只保留语法示例。
#
# 因此，比较针对两个内部实现相同的版本之间的**编排层**：各自如何表达四阶段流程、状态保存在哪里，
# 以及中途失败时会发生什么。这是教学实现，不是性能基准；对一个问题运行两次，不能判断哪个框架的
# 预测更好。
#
# **学习目标**：
# - 分别用直接组合类和类型化状态图两种方式表达相同的专业研究、聚合、辩论和监督流程，并指出状态图
#   增加了什么。
# - 说明各实现中的运行状态保存在哪里，并找出某个阶段中途失败时应从哪个入口开始调试。
# - 根据框架接管了哪些工作，以及通过它检查运行要付出什么代价，决定项目是否应采用编排框架。
#
# **书中对应内容**：§24.5（工程栈：框架与迁移）。
#
# **前置条件**：[`04_research_agent`](04_research_agent.ipynb) 至
# [`08_forecasting_pipeline`](08_forecasting_pipeline.ipynb)，这些 Notebook 构建了原生版本和
# LangGraph 版本所组合使用的专业类及流水线。
#
# **重放与实时模式**：默认（`RUN_LIVE = False`）会重放固定的 2026-06-09 原生版本和 LangGraph 捕获，
# 其中包含当时记录的真实模型交互和运行耗时。这两个版本运行时采用本章早期聚合方式，因此其数值出现时
# 会标为旧版记录。此模式不发起 API 调用，且在每台机器上的输出都相同。设置 `RUN_LIVE = True` 后，
# 会通过本章的 `LLMClient` 对当前问题运行两个版本；这会产生费用，且无法复现原数值。使用
# `LLM_PROVIDER=mock` 可调用确定性客户端。

# %%
"""框架比较：同一条四阶段流水线的原生实现和 LangGraph 实现。"""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

import math
import time
from datetime import date
from typing import TypedDict

import polars as pl
from agent_fixtures import get_chapter_contested_question
from agent_observability import TRACES_DIR, RunTrace, replay_llm_calls, trace_llm
from agent_pipeline import logodds_extremize, validate_probabilities
from agent_providers import TokenUsage, create_llm_client
from agent_research import ResearchAgent, format_agent_summary
from agent_schemas import AggregationResult, ForecastQuestion, ForecastResult
from agent_specialists import DebateAgent, SupervisorAgent
from agent_tools import create_search_client

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# 将 `RUN_LIVE` 保持为 `False` 时，会重放固定的 2026-06-09 运行：重新加载原生版本和 LangGraph 的
# 已保存轨迹，不发起 API 调用，报告的数字也就是当天测得的结果。设为 `True` 时，会针对当前问题实时运行
# 两个可执行版本，这会产生费用，也无法复现历史结果。
#
# `N_AGENTS`、`MAX_STEPS`、`DEBATE_ROUNDS` 和 `SUPERVISOR_QUERIES` 用于配置本章的专业类，原生和
# LangGraph 版本都会组合这些类，因此更改参数会以相同方式影响两者。正因如此，比较的是语句数和状态
# 所在位置，而非两个概率值。
#
# 在这里，轮次预算比其他部分更重要：耗尽轮次的智能体不会返回概率；如果某个版本中的所有智能体都这样，
# 看起来就像版本失败了，实际失败的却只是预算设置。
#
# `LLM_PROVIDER` 留空，因此工厂会选择第一个已配置密钥的提供方。CrewAI 部分不会调用模型：它只是打印
# 配置；CrewAI 自身的 LiteLLM 层也是本章轨迹记录器无法捕获调用的原因之一。

# %% tags=["parameters"]
RUN_LIVE = False
LLM_PROVIDER = ""
N_AGENTS = 3
MAX_STEPS = 5
DEBATE_ROUNDS = 2
SUPERVISOR_QUERIES = 2
PINNED_TRACES = {
    "Native Python": "10_framework_comparison_20260609T150909Z_ba1855847f4c.json",
    "LangGraph": "10_framework_comparison_20260609T151202Z_c8cba3007562.json",
}


# %% [markdown]
# <a id="shared-stages"></a>
#
# ## 共享阶段
#
# 状态会保留所有研究尝试，只有有依据的概率才会参与均值计算。发生弃答或阶段失败时，会停止后续模型调用，
# 并保留已有部分证据。置信度由模型自行报告，不是经过校准的可靠性评分。


# %%
class ForecastState(TypedDict, total=False):
    question: ForecastQuestion
    artifacts: list
    aggregation: object
    debate: object
    supervisor: object
    final_probability: float | None
    status: str
    failure_reason: str


def research_node(state, llm, search):
    artifacts = [
        ResearchAgent(llm, search, agent_id=f"agent_{i}", max_steps=MAX_STEPS).run(
            state["question"], market_price=None
        )
        for i in range(N_AGENTS)
    ]
    return {"artifacts": artifacts}


def aggregate_node(state):
    probs = [a.p_yes for a in state["artifacts"] if a.status == "accepted" and a.p_yes is not None]
    if not probs:
        return {"status": "abstained", "failure_reason": "No supported research forecasts"}
    validate_probabilities(probs)
    return {
        "aggregation": AggregationResult("mean", sum(probs) / len(probs), input_probabilities=probs)
    }


def summaries(state):
    return "\n\n".join(
        format_agent_summary(a) for a in state["artifacts"] if a.status == "accepted"
    )


def debate_node(state, llm):
    agent = DebateAgent(llm, max_rounds=DEBATE_ROUNDS)
    try:
        debate = agent.run(
            state["question"].question, summaries(state), state["aggregation"].raw_probability
        )
    finally:
        state["debate"] = agent.artifact
    return {"debate": debate}


def supervise_node(state, llm, search):
    q = state["question"]
    agent = SupervisorAgent(llm, search, max_queries=SUPERVISOR_QUERIES)
    try:
        sup = agent.run(
            q.question,
            summaries(state),
            date.fromisoformat(q.cutoff_date) if q.cutoff_date else None,
        )
    finally:
        state["supervisor"] = agent.artifact
    probability = state["aggregation"].raw_probability
    debate = state["debate"]
    if debate.consensus_reached:
        probability = (debate.bull_final_probability + debate.bear_final_probability) / 2
    if sup.confidence == "high" and sup.p_yes is not None:
        probability = sup.p_yes
    return {"supervisor": sup, "final_probability": logodds_extremize(probability, math.sqrt(3))}


def apply_stage(state, function, *args):
    if state.get("status") != "accepted":
        return state
    try:
        return {**state, **function(state, *args)}
    except Exception as exc:
        return {**state, "status": "failed", "failure_reason": str(exc), "final_probability": None}


def forecast_result(state):
    total = TokenUsage()
    for artifact in [*state.get("artifacts", []), state.get("debate"), state.get("supervisor")]:
        if artifact is not None:
            total += artifact.token_usage
    return ForecastResult(
        question=state["question"],
        agents=state.get("artifacts", []),
        aggregation=state.get("aggregation"),
        debate=state.get("debate"),
        supervisor=state.get("supervisor"),
        final_probability=state.get("final_probability"),
        status=state["status"],
        failure_reason=state.get("failure_reason"),
        total_token_usage=total,
    )


# %% [markdown]
# <a id="native-python"></a>
#
# ## 原生 Python
#
# 普通函数调用负责持有状态并按顺序执行各阶段。Python 调用栈使调试和失败处理过程保持可见。


# %%
def native_sdk_pipeline(question, llm, search):
    state = {"question": question, "status": "accepted"}
    for function, args in [
        (research_node, (llm, search)),
        (aggregate_node, ()),
        (debate_node, (llm,)),
        (supervise_node, (llm, search)),
    ]:
        state = apply_stage(state, function, *args)
    return forecast_result(state)


# %% [markdown]
# ## LangGraph
#
# 此图声明了相同的四个阶段和边。每个节点都会委托给相同函数，并保留相同产物。本例演示的是执行图；
# 持久化/检查点功能还需要单独配置。


# %%
def langgraph_pipeline(question, llm, search):
    from langgraph.graph import END, StateGraph

    graph = StateGraph(ForecastState)
    graph.add_node("research", lambda s: apply_stage(s, research_node, llm, search))
    graph.add_node("aggregate", lambda s: apply_stage(s, aggregate_node))
    graph.add_node("debate", lambda s: apply_stage(s, debate_node, llm))
    graph.add_node("supervise", lambda s: apply_stage(s, supervise_node, llm, search))
    graph.set_entry_point("research")
    graph.add_edge("research", "aggregate")
    graph.add_edge("aggregate", "debate")
    graph.add_edge("debate", "supervise")
    graph.add_edge("supervise", END)
    state = graph.compile().invoke({"question": question, "status": "accepted"})
    return forecast_result(state)


# %% [markdown]
# <a id="exercise-both-orchestrators-with-a-failure-fixture"></a>
#
# ## 使用失败夹具测试两种编排方式
#
# 这个明确标注为合成的客户端会尝试生成缺少依据的预测。两种编排方式都不应生成聚合结果或最终概率。
# 本测试不用于声称任何耗时或准确率结论。


# %%
class UnsupportedForecastFixture:
    model_name = "synthetic-unsupported-forecast"

    def complete_with_usage(self, messages, json_mode=True):
        return '{"action":"forecast","p_yes":0.9,"rationale":"No evidence"}', TokenUsage()


for pipeline in (native_sdk_pipeline, langgraph_pipeline):
    result = pipeline(
        ForecastQuestion("Synthetic unsupported question?"), UnsupportedForecastFixture(), None
    )
    assert result.status == "abstained" and result.final_probability is None
    assert result.aggregation is None
    print(f"{pipeline.__name__}: {result.status}; {len(result.agents)} attempts retained")

# %% [markdown]
# <a id="crewai-syntax-example"></a>
#
# ## CrewAI 语法示例
#
# CrewAI 使用智能体、任务和流程。下方配置仅作为源代码展示，不会实际执行。它没有研究工具或轨迹集成，
# 因此不能将其作为有证据支持的预测流水线进行比较。在将其输出用于研究预测前，必须先实现这些契约。

# %%
CREWAI_EXAMPLE = """from crewai import Agent, Task, Crew, Process
analyst = Agent(role="Research analyst", goal="Review supplied evidence", backstory="Forecasting analyst", llm=model)
task = Task(description=question_with_evidence, expected_output="Probability and source-linked rationale", agent=analyst)
crew = Crew(agents=[analyst], tasks=[task], process=Process.sequential)
# A live application would attach tools, validate outputs and retain actual messages.
"""
print(CREWAI_EXAMPLE)
print("CrewAI: syntax only; no probability, timing or performance measurement")

# %% [markdown]
# <a id="inspect-measured-captures-or-run-live"></a>
#
# ## 检查实测捕获或实时运行
#
# 默认表格报告原始测得的耗时和概率，不会假装用当前实现重新运行。新的实时运行会保留完整研究信息、
# 阶段输出、实际消息和耗时。不同的随机模型调用不是用于测试框架影响的受控实验。

# %%
rows, records = [], []
if RUN_LIVE:
    llm = create_llm_client(LLM_PROVIDER)
    search = create_search_client()
    question = get_chapter_contested_question()
    for label, pipeline in [
        ("Native Python", native_sdk_pipeline),
        ("LangGraph", langgraph_pipeline),
    ]:
        tracer = trace_llm(llm, label=label)
        started = time.perf_counter()
        result = pipeline(question, tracer, search)
        result.duration_seconds = time.perf_counter() - started
        run = RunTrace.from_result(
            result,
            notebook="10_framework_comparison",
            provider=llm.model_name,
            params={
                "variant": label,
                "n_agents": N_AGENTS,
                "max_steps": MAX_STEPS,
                "debate_rounds": DEBATE_ROUNDS,
                "supervisor_queries": SUPERVISOR_QUERIES,
                "statistical_correction_a": math.sqrt(3),
            },
            llm_calls=tracer.calls,
        )
        print(f"Saved {run.save().name}")
        records.append(run)
        rows.append(
            {
                "variant": label,
                "mode": run.execution_mode,
                "status": result.status,
                "duration_s": result.duration_seconds,
                "final_p": result.final_probability,
            }
        )
else:
    for label, filename in PINNED_TRACES.items():
        run = RunTrace.load(TRACES_DIR / filename)
        records.append(run)
        rows.append(
            {
                "variant": label,
                "mode": "replay",
                "status": "legacy_capture",
                "duration_s": run.params["elapsed_s"],
                "final_p": run.params["result"]["final_p"],
            }
        )
        print(f"{label}: {run.created_at}; {len(run.llm_calls)} actual captured model calls")
print(pl.DataFrame(rows))
print("CrewAI omitted: no inspectable measured capture")

# %%
print(replay_llm_calls(records[0].call_log()[:2], content_chars=600))
print("Full messages remain in the saved JSON; display excerpts are abbreviated.")

# %% [markdown]
# 语句数只统计编排层，不包括智能体类。CrewAI 的编排代码最冗长，因为每个智能体都包含 role / goal /
# backstory 三项配置，每个任务则包含 description / expected_output / context 列表。LangGraph 的额外
# 开销是类型化状态模式和四个简短节点函数；定义模式后，每个节点只需几条语句。原生 SDK 则是单个函数。
#
# 两个 `final_p` 值本就不应相同，其差异不能衡量编排方式：原生版本和 LangGraph 版本在相同证据规则下
# 运行相同专业类，因此数值不同只是因为它们是随机模型的两个样本。这正是比较结构——编写的语句、状态
# 所在位置、调试器接入点——而非预测是否一致的理由。
#
# <a id="comparison-matrix"></a>
#
# ## 比较矩阵
#
# | 维度 | 原生 SDK | CrewAI | LangGraph |
# |---|---|---|---|
# | **编排形式** | 函数调用栈 | `Crew` 中的角色型智能体 | 带类型化节点的 `StateGraph` |
# | **状态位置** | 局部变量 | 由框架传递的任务输出 | 显式 `TypedDict` |
# | **并行能力** | 手动处理（线程 / asyncio） | 可选的异步任务 | 条件边 / 并行边 |
# | **检查点** | 自行编写，如 Notebook 03 | 非一等能力 | 一等能力（`BaseCheckpointSaver`） |
# | **LLM 层** | 本章的 `LLMClient` | LiteLLM（自动检测提供方） | 透传节点所用的客户端 |
# | **调试入口** | 抛错的代码行 | CrewAI 循环内部 | `app.get_state(thread)` 快照 |
# | **完整轨迹捕获** | 一个客户端包装器 | 框架回调 / 详细日志 | 一个客户端包装器 |
# | **可视化调试** | print / pdb | 详细日志 | 图渲染 + 状态检查 |
# | **依赖规模** | 仅 LLM SDK | crewai + langchain 间接依赖 | langgraph + langchain 间接依赖 |
# | **学习曲线** | 低（仅 Python） | 中（角色 / 任务 / 流程） | 中高（图 + 状态） |
#
# 对于第 24 章这种流水线，重要差异集中在两列：LangGraph 提供显式的检查点抽象，而原生 Python 不会
# 增加编排依赖。迁移路径、可观测性方案、框架发展趋势带来的取舍，以及持久化/并行/条件流程压力何时
# 足以证明采用框架合理，详见书中 §24.5，而非本 Notebook。
#
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **这种结构的流水线应先从普通 Python 开始。** 它要求调用方编写的编排代码最少，并使每个失败都
#    对应到导致失败的代码行。这是关于本流水线结构的证据，不是框架排名。
# 2. **框架应对明确的压力提供解决方案，而非满足偏好。** LangGraph 的检查点抽象适用于运行中断后的
#    恢复；CrewAI 的角色和目标字段适用于需要明确角色和职责的场景。若没有这些实际压力，采用框架的
#    代价就只剩依赖和间接层。
# 3. **采用任何框架前，先问运行状态保存在哪里。** 这决定了运行出错时可以检查什么：可打印的局部变量、
#    框架任务输出，或可以生成快照的类型化状态对象。
# 4. **掌控模型客户端的框架也掌控可观测性。** CrewAI 直接驱动 LiteLLM，因此本章的轨迹记录器看不到
#    其调用。这就是此处展示其语法而非运行的原因：没有可检查的捕获记录，而跨越客户端边界的直接代价
#    就是无法捕获。
# 5. **两次运行得到的两个概率不是基准。** 原生版本和 LangGraph 版本共享内部实现，因此数值差异来自
#    采样，而非编排方式。框架比较需要结构指标，因此这里统计了语句数和状态位置。
#
# **当前实现的已知局限。** 这里只有一个问题、每种可执行版本运行一次、使用一个模型，而且三个版本中
# 只有两个真正执行。语句数量只是调用方需要编写多少代码的代理指标，并不表示需要理解多少内容：框架
# 可能用概念替代语句。耗时是在一台机器上对两个不同调用路径各测量一次，且采用本章早期聚合方式；
# 比较矩阵描述的框架版本也会变化。
#
# **下一步**：[`11_research_operator`](11_research_operator.ipynb) 针对真实案例研究注册表重放一个
# 接近生产环境的操作器循环。
#
# **书中对应内容**：第 24.5 节讨论迁移路径、能够证明采用框架合理的持久化/并行/条件流程压力，以及
# 生态系统版本说明。
