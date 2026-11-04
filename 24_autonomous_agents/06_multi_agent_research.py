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
# <a id="multi-agent-research"></a>
#
# # 多智能体研究
#
# **Docker 镜像**：`ml4t`
#
# 一个研究智能体只给出一个答案，无法判断这是经过深思熟虑的概率，还是搜索碰巧带来的结果。运行多个
# 智能体是成本最低的检查方式，但前提是它们的意见存在差异：三个智能体返回相同数值，相当于将一个
# 智能体的成本付了三次。
#
# 本 Notebook 并行运行 [`04_research_agent`](04_research_agent.ipynb) 中智能体的三个副本，针对同一个
# 问题，并检查返回结果。三个副本的区别只有标识符，这正是本例的设计：不设置角色、参数，也不指定
# 任何会让它们产生差异的内容。仍有两种因素可能造成差异——模型对回复进行采样，以及每个智能体的
# 搜索返回了不同文档——但本次运行无法区分这两种因素。
#
# **本次运行能说明什么，不能说明什么。** 下方数值来自 2026-06-09 的一次实时捕获（`claude-sonnet-4`，
# Tavily 搜索），默认会重放，因此每次运行 Notebook 时图表都相同。针对一个问题的一次捕获只能说明，
# 相同智能体组成的面板并非完全退化。这不是实验：此处没有分别改变温度、检索或问题措辞，因此无法
# 将差异归因于其中任何一项。另外，每条提示词都包含市场自身的概率，因此不能把智能体接近市场的程度
# 解读为预测能力。
#
# **学习目标**：
# - 并发运行多个智能体，并分别记录每个智能体的对话及其归属。
# - 阅读面板时间线，区分真实分歧与同一个智能体运行三次。
# - 聚合前排除未能生成预测的智能体。
# - 展示假设相关性对聚合结果的影响，并与智能体预测之间的差距比较。
# - 说明一次带日期的多智能体运行捕获能够及不能够证明什么。
#
# **书中对应内容**：第 24 章第 24.7 节（多智能体预测系统——智能体集成）
#
# **前置条件**：[`04_research_agent`](04_research_agent.ipynb)（智能体）、
# [`05_aggregation_math`](05_aggregation_math.ipynb)（聚合规则）。

# %%
"""多智能体研究：多个智能体并行回答同一个问题。"""

import sys

from utils.paths import get_chapter_dir

sys.path.insert(0, str(get_chapter_dir(24)))

from concurrent.futures import ThreadPoolExecutor, as_completed

import polars as pl
from agent_fixtures import get_chapter_clear_question
from agent_observability import (
    TRACES_DIR,
    RunTrace,
    merge_calls,
    replay_llm_calls,
    show_agents,
    trace_llm,
)
from agent_pipeline import neyman_extremize, neyman_extremize_weighted
from agent_providers import TokenUsage, create_llm_client
from agent_research import ResearchAgent, format_agent_summary
from agent_schemas import AgentForecastArtifact
from agent_tools import create_search_client

# %% tags=["parameters"]
# 默认的 RUN_LIVE=False 会重放 PINNED_TRACE 中指定的固定轨迹：Notebook 重新加载已保存的运行记录，
# 不发起 API 调用，因此输出稳定且与本章一致。若要实时预测当前问题，请将 RUN_LIVE 设为 True；该路径
# 需要 API 密钥，产生的数值也会不同。
RUN_LIVE = False
PINNED_TRACE = "06_multi_agent_research_20260609T141413Z_9fc4a2655471.json"

# 实时运行设置（RUN_LIVE=False 时忽略）。留空时从 .env 读取提供方（LLM_PROVIDER + LLM_API_KEY）；
# 捕获记录使用的是 claude-sonnet-4。若要改用开放模型，可设置 LLM_PROVIDER="openrouter"、
# LLM_MODEL="deepseek/deepseek-chat-v3.1"（开放模型通常会在预测前执行更多搜索，因此应提高
# MAX_STEPS）。LLM_PROVIDER="mock" 仅用于确定性的 CI 冒烟测试，无法复现捕获的预测。
LLM_PROVIDER = ""
N_AGENTS = 3
MAX_STEPS = 5
MAX_SEARCH_RESULTS = 5

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 三个智能体共用一个模型客户端和一个搜索客户端。每个智能体只有不同的 `agent_id`，其他全部相同：
# 提示词相同、工具相同、采样温度相同。没有任何设置是为了让它们产生分歧。仍有两种因素可能造成
# 分歧：模型自身的采样，以及每个智能体搜索返回的不同文档。下方时间线展示了后一种情况；本例无法
# 将两者区分开来。
#
# 问题来自 `agent_fixtures.py` 中的 `CHAPTER_CLEAR_QUESTION`：*“美国会在 2026 年底前陷入衰退吗？”*，
# 并附有 2026-06-09 记录的预测市场概率。
#
# **每条提示词都包含该市场概率。** 下方会将其作为 `market_price` 传给 `agent.run`，因此每个智能体
# 搜索前都已看到市场的答案。这使智能体与市场的比较变成循环论证，也正因如此，下方图表将市场线标为
# 上下文，而非基准。若要设计与市场进行比较的智能体测试，就应像
# [`04_research_agent`](04_research_agent.ipynb) 那样不提供该概率。

# %%
if RUN_LIVE:
    llm = create_llm_client(LLM_PROVIDER)
    search = create_search_client()
    question = get_chapter_clear_question()
    provider_name = llm.model_name
    n_agents = N_AGENTS
else:
    # 重放：加载固定轨迹，并重建其预测的问题。
    pinned_run = RunTrace.load(TRACES_DIR / PINNED_TRACE)
    question = pinned_run.question_obj()
    provider_name = pinned_run.provider
    n_agents = len(pinned_run.agents)

print(f"Mode:         {'LIVE' if RUN_LIVE else 'REPLAY (pinned 2026-06-09 trace)'}")
print(f"Provider:     {provider_name}")
print(f"Question:     {question.question}")
print(f"Market p_yes: {question.current_market_price}")
print(f"Agents:       {n_agents}")

# %% [markdown]
# <a id="running-agents-in-parallel"></a>
#
# ## 并行运行智能体
#
# `ThreadPoolExecutor` 会并发运行智能体。每个智能体独立决定搜索内容和预测时机。


# %%
def run_agent(agent_id: str):
    """在独立轨迹记录器下运行单个研究智能体。

    线程池中的工作线程共用同一个 `llm` 和 `search` 客户端，因此此处的线程安全性取决于提供方能否
    处理并发调用。Anthropic 和 Tavily 客户端支持并发；若替换为不支持并发的提供方，应在此函数内部
    创建客户端。

    每个智能体都会用标记为 `agent_id` 的专属 `TracingLLMClient` 包装共享客户端。它会记录智能体发送的
    每条提示词和收到的每个原始回复——也就是完整对话，而不只是解析后的预测。每智能体独立的轨迹记录器
    可确保捕获过程线程安全，并正确归属各项调用。之后再合并调用日志。
    """
    tracer = trace_llm(llm, label=agent_id)
    agent = ResearchAgent(
        llm=tracer,
        search=search,
        agent_id=agent_id,
        max_steps=MAX_STEPS,
        max_search_results=MAX_SEARCH_RESULTS,
    )
    return agent.run(question, market_price=None), tracer


artifacts: list[AgentForecastArtifact] = []

if RUN_LIVE:
    tracers = []
    with ThreadPoolExecutor(max_workers=N_AGENTS) as pool:
        futures = {pool.submit(run_agent, f"agent_{i}"): i for i in range(N_AGENTS)}
        for future in as_completed(futures):
            artifact, tracer = future.result()
            artifacts.append(artifact)
            tracers.append(tracer)
    llm_calls = merge_calls(*tracers)
else:
    # 重放：恢复已保存的产物和模型原始对话。下方显示单元无法区分这些内容与实时运行输出。
    artifacts = pinned_run.agent_artifacts()
    llm_calls = pinned_run.call_log()

# 按 agent_id 排序，确保显示顺序一致
artifacts.sort(key=lambda a: a.agent_id)

# %% [markdown]
# <a id="what-each-agent-returned"></a>
#
# ## 每个智能体的返回结果
#
# 概率、置信度、情绪，以及各智能体为得到结果收集了多少证据。最后两列与第一列同样重要：一个智能体
# 搜索两次、另一个搜索六次，即使概率相同，它们做的事情也不一样。

# %%
total_tokens = TokenUsage()
for a in artifacts:
    total_tokens = total_tokens + a.token_usage

panel_df = pl.DataFrame(
    [
        {
            "agent_id": a.agent_id,
            "status": a.status,
            "p_yes": round(a.p_yes, 3) if a.p_yes is not None else None,
            "confidence": round(a.confidence, 3),
            "sentiment": a.sentiment.value,
            "queries": a.search_queries_made,
            "sources": a.sources_consulted,
        }
        for a in artifacts
    ]
)
print(f"Market p_yes (Polymarket):  {question.current_market_price:.2f}")
print(f"Total agent tokens:         {total_tokens.total_tokens:,}\n")
panel_df

# %% [markdown]
# <a id="reading-the-agents-not-the-aggregate"></a>
#
# ## 阅读智能体轨迹，而不只看聚合结果
#
# 该表只展示每个智能体的答案，不包含其推理过程。`show_agents` 会呈现三个智能体的完整捕获时间线：
# 每条查询、返回文档的标题、日期、URL 和摘要，以及未经截断的理由、关键发现和不确定性。每个产物都
# 在其 `traces` 中保存这些内容，即 [`04_research_agent`](04_research_agent.ipynb) 构建的
# `AgentTrace` 记录。
#
# 将时间线并列阅读，可以回答柱状图无法回答的问题。三个智能体通过不同搜索路径得出相似数值，代表三条
# 观测；如果三个智能体获取了相同文档并逐步进行相同推理，那就只是一条观测打印三次，聚合后会产生
# 毫无依据的确信。相同智能体组成的面板容易出现后一种情况，因此在信任聚合结果前值得先检查。

# %%
print(show_agents(artifacts))

# %% [markdown]
# <a id="aggregating-the-panel"></a>
#
# ## 聚合预测面板
#
# [`05_aggregation_math`](05_aggregation_math.ipynb) 介绍三种将三个概率合并为一个的方法：
#
# | 方法 | 假设条件 |
# |---|---|
# | 简单均值 | 除预测本身外不作其他假设 |
# | Neyman | 给定两两相关性，而非从数据中估计 |
# | 加权 Neyman | 除该相关性外，还假设置信度数值有意义 |
#
# 只有实际生成预测的产物才能参与任何一种聚合。耗尽步数预算的智能体会保留循环的回退概率；如果将
# 该概率纳入平均值，就会因为一个从未作答的智能体而把面板结果拉向五五开。

# %%
forecast_artifacts = [a for a in artifacts if a.p_yes is not None]
if not forecast_artifacts:
    run = RunTrace.capture(
        notebook="06_multi_agent_research",
        provider=provider_name,
        question=question,
        agents=artifacts,
        llm_calls=llm_calls,
        status="abstained",
    )
    raise RuntimeError(f"All researchers abstained. Diagnostic trace: {run.save()}")
probs = [a.p_yes for a in forecast_artifacts]
weights = [a.confidence for a in forecast_artifacts]

simple_mean = sum(probs) / len(probs)
result_neyman = neyman_extremize(probs, base=0.5, correlation=0.3)
result_weighted = neyman_extremize_weighted(probs, weights, base=0.5, correlation=0.3)

agg_df = pl.DataFrame(
    [
        {
            "method": "Simple mean",
            "aggregate": round(simple_mean, 3),
            "d": None,
            "n_eff": None,
        },
        {
            "method": "Neyman (ρ=0.3)",
            "aggregate": round(result_neyman.extremized_probability, 3),
            "d": round(result_neyman.extremization_factor, 3),
            "n_eff": round(result_neyman.effective_n, 2),
        },
        {
            "method": "Weighted Neyman",
            "aggregate": round(result_weighted.extremized_probability, 3),
            "d": round(result_weighted.extremization_factor, 3),
            "n_eff": round(result_weighted.effective_n, 2),
        },
    ]
)
agg_df

# %% [markdown]
# 两种 Neyman 结果都比均值离基准率更远，这正是极值化的作用。两种结果之间的差异完全来自置信度
# 权重；而这些权重取决于各概率与五五开的距离，并非任何测量结果。因此，两条线彼此接近并不意味着
# 可以放心。

# %% [markdown]
# <a id="how-much-the-correlation-assumption-decides"></a>
#
# ## 相关性假设的影响有多大
#
# $\rho$ 是 Neyman 极值化中本次运行没有测量的唯一输入，却也是对答案影响最大的输入。在同一组三个
# 预测上扫描该参数，可以看出聚合结果中有多少来自证据，又有多少来自假设。

# %%
correlation_rows = []
for rho in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]:
    r = neyman_extremize(probs, base=0.5, correlation=rho)
    rw = neyman_extremize_weighted(probs, weights, base=0.5, correlation=rho)
    correlation_rows.append(
        {
            "correlation": rho,
            "neyman": round(r.extremized_probability, 3),
            "weighted_neyman": round(rw.extremized_probability, 3),
            "shift_from_mean": round((r.extremized_probability or 0) - simple_mean, 3),
        }
    )
correlation_df = pl.DataFrame(correlation_rows)
correlation_df

# %% [markdown]
# 在高依赖一端，该面板被视为略多于一条观测，聚合结果接近均值。在独立一端，该面板被视为三条观测；
# 公式会将结果推得远低于基准率，以至于超出单位区间，图上显示的则是下限值。智能体自身的预测不会
# 沿这些曲线移动；发生变化的只有假设。
#
# 当截断值决定了最终答案时，应明确指出，而非忽略它。截断不属于理论本身；它的作用是确保函数始终
# 返回下游可视为概率的数值。若截断生效，说明该方法在此面板上失效，而不是得到了答案。从图左侧应
# 得出的结论是：若假设三位智能体相互独立，这种离五五开如此远的三智能体面板会被公式映射到单位
# 区间之外，因此公式无法给出答案；不能据此认为聚合结果就是下限值，也不能说这三位智能体实际相关。
#
# 本次运行没有估计 $\rho$；加权版本使用的置信度也来自 [`04_research_agent`](04_research_agent.ipynb)
# 中按极端程度计算的启发式，而非能力测量值。因此应报告均值；曲线则说明正确估计相关性会对结果
# 产生多大影响。

# %% [markdown]
# <a id="what-the-next-stages-receive"></a>
#
# ## 后续阶段接收什么内容
#
# 辩论和监督者协调阶段不会直接读取产物，而是读取这份摘要：智能体 ID、概率和置信度、理由开头，
# 以及模型列举时的前几项关键发现。这三个理由都没有列举内容——都是连续散文——所以下方不会显示
# 发现部分；这正是 [`04_research_agent`](04_research_agent.ipynb) 所说的字段记录模型如何呈现理由。
# 其他所有内容——完整搜索轨迹、证据和不确定性——都会保留在记录中，不会放进下一阶段的提示词；
# 这既是上下文预算决策，也是设计决策。

# %% [markdown]
# 相关性数值是示例假设，并非对这些模型依赖关系的测量。置信度权重来自模型报告或启发式规则，并非
# 校准后的可靠性估计。敏感性扫描用于查看这些假设如何改变计算结果，而非证明性能优势。

# %%
all_summaries = "\n\n---\n\n".join(format_agent_summary(a) for a in forecast_artifacts)
print(all_summaries)

# %% [markdown]
# <a id="search-execution-audit"></a>
#
# ## 搜索执行审计
#
# 将所有智能体的搜索步骤汇总到一张表中，可以一目了然地看到面板如何收集证据：谁问了什么，以及返回
# 了多少内容。多个智能体重复出现的查询代表共享检索，这是可能导致意见一致的两个因素之一；该表展示
# 了重叠情况，但仅凭此表无法将概率差异归因于该因素。

# %%
audit_df = pl.DataFrame(
    [
        {
            "agent_id": a.agent_id,
            "step": t.step,
            "query": t.query,
            "results": len(t.results),
        }
        for a in artifacts
        for t in a.traces
        if t.action == "search"
    ]
)
audit_df

# %% [markdown]
# 这两项计数共同限定了本次运行的用途。每条提示词都包含市场价格，因此智能体搜索前就已获知市场给出
# 的答案，接近该价格不能说明其预测能力。没有任何结果带有发布日期，因此无法证明文档在问题提出前
# 已经可用；轨迹只能复现智能体看到的内容，无法确定其日期。

# %% [markdown]
# <a id="persisting-the-full-run-trace"></a>
#
# ## 持久化完整运行轨迹
#
# 审计智能体意味着能够准确重建它看到了什么、说了什么。`RunTrace.capture` 会将问题、参数、每个智能体
# 的结构化产物、聚合结果，以及完整的模型原始对话（`llm_calls`——由上方各智能体的
# `TracingLLMClient` 捕获的每条提示词和回复）打包到同一个对象中；`save()` 再将其以 JSON 格式写入
# `forecast_traces/`。上方重放路径会重新加载该文件，它是此次时点运行的持久记录，市场和网络证据变化
# 很久之后，审阅者仍可重新打开检查。实时运行（`RUN_LIVE = True`）会在此写入新轨迹；默认重放运行
# 则只报告加载的固定轨迹，不会覆盖它。

# %%
if RUN_LIVE:
    run = RunTrace.capture(
        notebook="06_multi_agent_research",
        provider=provider_name,
        question=question,
        params={
            "n_agents": N_AGENTS,
            "max_steps": MAX_STEPS,
            "max_search_results": MAX_SEARCH_RESULTS,
        },
        agents=artifacts,
        aggregation=result_neyman,
        final_probability=result_neyman.extremized_probability,
        notes="Parallel research agents on the pinned one-directional question.",
        llm_calls=llm_calls,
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
# <a id="the-raw-conversation"></a>
#
# ## 原始对话
#
# 上方时间线是解析后的轨迹。下方展示模型实际接收和发送的内容。对于第一个智能体，
# `replay_llm_calls` 会按顺序打印每条消息——系统提示词、问题，以及反馈回来的每项工具结果——并
# 展示每一步返回的完整 JSON。
#
# 如果预测看起来有误，审计最终就要检查这里。解析出的理由、搜索查询和概率都源自这些回复，因此摘要
# 与来源之间有分歧时，应以这里为准。传入 `content_chars=None` 可查看完整内容。

# %%
agent_0_calls = [c for c in llm_calls if c.label == "agent_0"]
print(replay_llm_calls(agent_0_calls, content_chars=600))

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **相同的智能体会产生分歧，这就是面板的全部价值。** 这三个智能体完全相同：提示词、工具、客户端
#    和采样温度都相同，但仍会给出三个不同答案；差异来自模型采样和各智能体搜索返回的内容，两者在
#    本次运行中无法区分。
# 2. **只有面板成员分别有价值时，聚合面板才有意义。** 聚合前先阅读时间线。不同搜索路径得出相近
#    结论才算证据；若智能体拿到相同文档并逐步进行相同推理，那就是一个智能体运行三次，聚合只会
#    报告虚假确信。
# 3. **极值化对答案的影响超过面板自身差异。** 对同一组三个预测扫描相关性假设，聚合结果的变化幅度
#    大于预测之间的差距。若没有相关性估计，应报告均值，并将 Neyman 数值视为围绕均值的敏感性分析。
# 4. **将市场自身概率告知智能体，就无法独立验证市场。** 此次捕获在每条提示词中加入了市场价格，
#    因此智能体接近该价格不能作为其预测能力的证据。
# 5. **并行运行依赖线程池和各智能体独立的轨迹记录器。** 智能体共用模型客户端和搜索客户端，因此
#    两者都必须支持并发调用；每个智能体使用自己的记录器，以确保捕获的对话归属正确。
#
# **当前实现的已知局限。** 一次捕获、一个问题、三个智能体：差异没有误差线，也无法证明会再次出现。
# 加权聚合所用的置信度来自 [`04_research_agent`](04_research_agent.ipynb) 的极端程度启发式，
# 并非能力测量值。检索结果都没有发布日期，因此无法据此评估时点预测。智能体之间的差异只来自采样；
# 若要构建多样化面板，应改变模型、搜索索引或问题表述。
#
# **下一步**：[`07_adversarial_debate`](07_adversarial_debate.ipynb) 会让存在分歧的面板围绕正反两方
# 展开辩论，使分歧发挥作用。
#
# **书中对应内容**：第 24.7 节介绍多智能体预测系统。
