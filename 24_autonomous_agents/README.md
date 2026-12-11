<a id="chapter-24-autonomous-agents"></a>

# 第 24 章：自主智能体

量化金融越来越依赖不止于执行固定预测函数的系统。前面的章节重点介绍了根据结构化数据估计收益及其他目标的机器学习模型。本章转向智能体工作流：这类系统会收集证据、使用工具、维护状态、协调中间步骤，并生成可供复核、重放、评分和审计的产物。

<a id="learning-objectives"></a>

## 学习目标

- 说明智能体工作流何时能为量化金融增加价值，以及何时常规统计方法、规则系统或批处理流水线仍是更好的选择。
- 区分 ReAct、Tree of Thoughts 和 Reflexion 的作用，并为证据驱动的金融任务选择合适的推理预算。
- 设计明确的状态与记忆模式，以支持来源追溯、检查点保存、重放、模式演进和结果产生后的评估。
- 为研究、预测和工作流智能体规定可靠的工具契约、结构化输出、来源政策和上下文工程规则。
- 比较单智能体、多智能体和操作员式架构，并制定从 Notebook 原型迁移到运行服务的路径，同时保留可见性和控制能力。
- 构建以证据为先的预测工作流，包含结构化输出提取、轨迹检查、可重放产物、聚合、校准和评估。
- 设计范围受限的研究迭代操作器，使其使用编码、数据、注册表和技能检索工具，同时保持可审计性并支持人工复核。
- 明确使智能体输出达到决策级别所需的运行、统计和安全控制，包括时点完整性、考虑污染因素的测试、可观测性、策略门禁、沙箱和人工审批边界。

<a id="sections"></a>

## 章节内容

<a id="241-from-prediction-functions-to-agentic-workflows"></a>

### 24.1 从预测函数到智能体工作流

大型语言模型改变了量化工作的结构（Korinek，2025）。传统流水线通过固定转换将工程化特征映射为输出：模型接收特征向量并返回预测。**智能体流水线增加了一个自适应层**，可以检查证据、判断缺少哪些信息、调用工具检索信息，并在生成输出前更新持久化状态。

- [`01_react_reasoning`](01_react_reasoning.ipynb) - 重放捕获的 ReAct 会话，并展示提供方选择、有界搜索和原始消息轨迹。合成流程测试会明确标注。
- [`02_tool_contracts`](02_tool_contracts.ipynb) - 使用带标签的合成搜索夹具，演示类型化工具模式、经过验证的参数、来源追溯和返回领域筛选。
- [`03_state_and_memory`](03_state_and_memory.ipynb) - 使用带标签的教学夹具，演示显式状态、检查点往返，以及覆盖度、新鲜度和一致性门槛。
- [`04_research_agent`](04_research_agent.ipynb) - 只有保留了证据并附有引用理由，才接受有限概率值。缺乏支持的尝试会弃答，失败时保留部分轨迹。
- [`05_aggregation_math`](05_aggregation_math.ipynb) - 使用带标签的数学示例演示聚合、线性 Neyman 极值化、对数胜算极值化，以及在留出数据上拟合 Platt 校准器。
- [`08_forecasting_pipeline`](08_forecasting_pipeline.ipynb) - 组合已接受智能体的均值、可选辩论、高置信度且带引用的监督者更新，以及固定的 AIA 对数胜算修正。一次新的十月捕获保留了针对未解决问题的真实模型和工具调用。
- [`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb) - 保留并恢复历史面板，对十个问题中的八个评分，并区分适当评分规则和诊断指标。演示留出拟合、覆盖度、受限搜索策略和选定的注入检测测试。
- [`10_framework_comparison`](10_framework_comparison.ipynb) - 在共享阶段中运行原生 Python 和 LangGraph，包括合成弃答测试。CrewAI 仅展示配置，不声称实际执行或运行时长。

<a id="242-cognitive-architectures--how-agents-reason"></a>

### 24.2 认知架构：智能体如何推理

推理模式是智能体设计的基础，但只是系统中的一层。这里讨论的模式建立在思维链提示（Wei 等人，2023）之上；该研究表明，外显中间推理步骤可以在不微调的情况下提高多步准确率。Li 等人（2025）综述了 LLM 推理架构的完整范围，从快速模式匹配到审慎的多步搜索。生产环境中的推理质量还取决于工具契约、状态可见性和评估基础设施，后续章节会讨论这些主题。本节介绍三个关键框架作为构建模块，并说明何时值得承担各自的复杂度。

- [`01_react_reasoning`](01_react_reasoning.ipynb) - 重放捕获的 ReAct 会话，并展示提供方选择、有界搜索和原始消息轨迹。合成流程测试会明确标注。

<a id="243-agent-memory--state-persistence-and-replay"></a>

### 24.3 智能体记忆：状态、持久化和重放

选定推理模式后，下一项设计任务就是记忆。在金融智能体工作流中，记忆决定系统是否可测试、可审计。一次性提示词可以生成看似合理的回答，但持久工作流需要在多个时间尺度上明确保存记忆：单个推理步骤内、一次任务会话内，以及间隔数周或数月的会话之间。

- [`03_state_and_memory`](03_state_and_memory.ipynb) - 使用带标签的教学夹具，演示显式状态、检查点往返，以及覆盖度、新鲜度和一致性门槛。

<a id="244-tool-integration--contracts-controls-and-context-engineering"></a>

### 24.4 工具集成：契约、控制和上下文工程

明确状态之后，工具集成就成为下一个控制面。工具将语言模型的推理转化为可验证的操作：查询股票报价、检索申报索引，或计算滚动统计量。在金融领域，工具设计往往是决定智能体质量的主要因素，其影响甚至超过提示工程和模型选择。

- [`02_tool_contracts`](02_tool_contracts.ipynb) - 使用带标签的合成搜索夹具，演示类型化工具模式、经过验证的参数、来源追溯和返回领域筛选。

<a id="245-the-engineering-stack--frameworks-and-migration"></a>

### 24.5 工程栈：框架与迁移

根据前面各节确立的工具和状态要求，框架选择就成为一个实现问题。关于框架的讨论往往被描述为排名问题：哪个库的基准测试得分最高？对于金融智能体工作流，这种说法通常没有帮助，因为真正的约束并非基准准确率，而是状态可见性、重放能力和策略执行。更好的问题是：哪个框架最能支持目标工作流所需的控制措施？

- [`10_framework_comparison`](10_framework_comparison.ipynb) - 在共享阶段中运行原生 Python 和 LangGraph，包括合成弃答测试。CrewAI 仅展示配置，不声称实际执行或运行时长。

<a id="246-designing-the-research-agent-at-the-heart-of-the-pipeline"></a>

### 24.6 设计研究智能体：流水线的核心

本节在单智能体场景中落实前面各节的设计模式。工作流保持只读并以证据为依据。目标是使用网页搜索和提供的证据，对事件问题给出概率预测。每个被接受的预测都必须保留证据并提供带引用的理由。在将相同控制措施组合进更大的多智能体流水线之前，系统会持久化足够的产物，以便重放和检查。输出模式中包含概率字段，并不意味着原始研究概率已经过校准。

- [`04_research_agent`](04_research_agent.ipynb) - 只有保留了证据并附有引用理由，才接受有限概率值。缺乏支持的尝试会弃答，失败时保留部分轨迹。

<a id="247-multi-agent-forecasting-systems"></a>

### 24.7 多智能体预测系统

*第 24.6 节*建立了单智能体研究基线。本节将其扩展为多智能体预测架构，以提升概率质量、可追溯性和评估的可复现性。综合示例是预测系统，而不是自主交易引擎。其设计借鉴了 AIA Forecaster 和 AlphaAgents。

- [`05_aggregation_math`](05_aggregation_math.ipynb) - 使用带标签的数学示例演示聚合、线性 Neyman 极值化、对数胜算极值化，以及在留出数据上拟合 Platt 校准器。
- [`06_multi_agent_research`](06_multi_agent_research.ipynb) - 重放并行研究智能体并比较聚合敏感性。意见一致或不一致，都不能证明信息彼此独立或结果准确。
- [`07_adversarial_debate`](07_adversarial_debate.ipynb) - 重放多空辩论、跟踪概率差异并演示共识检测。估计值发生变化，并不能证明预测能力有所提高。
- [`08_forecasting_pipeline`](08_forecasting_pipeline.ipynb) - 组合已接受智能体的均值、可选辩论、高置信度且带引用的监督者更新，以及固定的 AIA 对数胜算修正。一次新的十月捕获保留了针对未解决问题的真实模型和工具调用。
- [`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb) - 保留并恢复历史面板，对十个问题中的八个评分，并区分适当评分规则和诊断指标。演示留出拟合、覆盖度、受限搜索策略和选定的注入检测测试。
- [`10_framework_comparison`](10_framework_comparison.ipynb) - 在共享阶段中运行原生 Python 和 LangGraph，包括合成弃答测试。CrewAI 仅展示配置，不声称实际执行或运行时长。

<a id="248-the-ml4t-research-agent"></a>

### 24.8 ML4T 研究智能体

*第 24.6 节*和*第 24.7 节*中的预测工作流会在智能体返回校准概率时结束。这些系统很有价值，而且本书网站上运行着一个实时多智能体预测器；不过，它们的产物更接近事件预测，而不是本书前面部分逐步建立的系统化交易研究流程。*第 20 章*在九个案例研究中将该流程推进到了第一个决策点。

- [`11_research_operator`](11_research_operator.ipynb) - 在案例研究产物上重放两个已保留的操作器实验。除非调用方提供外部隔离，否则实时 Bash 命令会在主机上运行。

<a id="249-preparing-for-production"></a>

### 24.9 面向生产环境的准备

预测智能体原型在 Notebook 中表现出色，到了生产环境仍可能失败。常见原因包括非确定性、隐蔽的数据泄漏、可观测性不足和成本失控。定义综合架构之后，下一个设计挑战是运行稳健性：通过控制措施使预测质量主张达到决策级别。本章中的这一转变并非假设。Notebook 序列最终会构建一个生产演示，将预测流水线包装在配置档案、预测市场连接器、持久化存储、评估命令和发布作业中。

- [`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb) - 保留并恢复历史面板，对十个问题中的八个评分，并区分适当评分规则和诊断指标。演示留出拟合、覆盖度、受限搜索策略和选定的注入检测测试。

<a id="2410-security-and-governance"></a>

### 24.10 安全与治理

本节在*第 24.9 节*的生产控制基础上，正式说明金融智能体系统的安全和治理要求。安全始于架构：本章默认采用只读预测和研究，从而缩小攻击面并简化策略执行。生产演示也保留了这一边界。它会获取市场信息、搜索证据、保存预测并发布产物，但不会自动下单或投入资金。无论选择哪种框架，这里介绍的控制措施都适用；任何接触金融数据或生成供决策者使用的输出的部署，都应将其视为前置条件。

- [`09_evaluation_and_governance`](09_evaluation_and_governance.ipynb) - 保留并恢复历史面板，对十个问题中的八个评分，并区分适当评分规则和诊断指标。演示留出拟合、覆盖度、受限搜索策略和选定的注入检测测试。

<a id="running-the-notebooks"></a>

## 运行 Notebook

离线默认设置会重放已保留的模型/工具运行，或使用带标签的数学和失败夹具。历史记录仍可用，但须注意其来源限制。实时模式需要配置模型和搜索提供方；若集成不可用，会明确报错。

恢复的已解决问题面板展示的是评分和污染影响，而不是纯粹的预测能力。十月新捕获的记录验证了系统对未解决问题的真实执行，但没有准确率评分。这些示例展示了公开的 AIA 原则，并未复现 Bridgewater 的专有提示词、数据或已报告的表现。

只有在明确需要付费模型调用或本地模型调用时，才设置 RUN_LIVE。解读概率前，请检查已保存的问题、解决规则、截止日期、消息、证据和状态。存在引用意味着可以检查来源，但并不代表理由中的每项主张都已验证。

```bash
# 在仓库根目录运行
uv run python 24_autonomous_agents/<notebook>.py

# 在禁用网络和凭据的条件下验证所有 Notebook
uv run python scripts/verify_ch24_notebooks.py
```

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**进阶**

- [恰当评分规则](https://ml4trading.io/primer/proper-scoring-rules/)
- [金融事件预测的恰当评分规则](https://ml4trading.io/primer/proper-scoring-rules-for-financial-event-forecasts/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Irene Aldridge et al.** (2025). [Agentic Artificial Intelligence in Finance: A Comprehensive Survey](https://doi.org/10.2139/ssrn.5803628).
- **Rohan Alur et al.** (2025). [AIA Forecaster: Technical Report](https://doi.org/10.48550/arXiv.2511.07678).
- **Andrew Ang et al.** (2026). [The Self Driving Portfolio: Agentic Architecture for Institutional Asset Management](https://doi.org/10.48550/arXiv.2604.02279).
- **Chanyeol Choi et al.** (2025). [FinDER: Financial Dataset for Question Answering and Evaluating Retrieval-Augmented Generation](https://doi.org/10.48550/arXiv.2504.15800).
- **Francesco A. Fabozzi and Marcos López de Prado** (2025). [Implementing AI Foundation Models in Asset Management: A Practical Guide](https://doi.org/10.3905/jpm.2025.1.778). *The Journal of Portfolio Management*.
- **Ziang Fang and Jason Moore** (2025). What AI Can (and Can't Yet) Do for Alpha.
- **Yaxuan Kong et al.** (2024). [Large Language Models for Financial and Investment Management: Models, Opportunities, and Challenges](https://doi.org/10.3905/jpm.2024.1.646). *The Journal of Portfolio Management*.
- **Anton Korinek** (2025). [AI Agents for Economic Research](https://doi.org/10.3386/w34202).
- **Hoyoung Lee et al.** (2025). [Your AI, Not Your View: The Bias of LLMs in Investment Analysis](https://doi.org/10.48550/arXiv.2507.20957).
- **Zhong-Zhi Li et al.** (2025). [From System 1 to System 2: A Survey of Reasoning Large Language Models](https://doi.org/10.48550/arXiv.2502.17419).
- **Alejandro Lopez-Lira** (2025). [Can Large Language Models Trade? Testing Financial Theories with LLM Agents in Market Simulations](https://doi.org/10.48550/arXiv.2504.10789).
- **Alejandro Lopez-Lira et al.** (2025). [The Memorization Problem: Can We Trust LLMs' Economic Forecasts?](https://doi.org/10.2139/ssrn.5217505).
- **OWASP** (2025). [OWASP Top 10 for LLM Applications 2025](https://genai.owasp.org/resource/owasp-top-10-for-llm-applications-2025/).
- **Noah Shinn et al.** (2023). [Reflexion: Language Agents with Verbal Reinforcement Learning](https://doi.org/10.48550/arXiv.2303.11366).
- **Jason Wei et al.** (2023). [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://doi.org/10.48550/arXiv.2201.11903).
- **Qianqian Xie et al.** (2024). [Finben: A holistic financial benchmark for large language models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/adb1d9fa8be4576d28703b396b82ba1b-Abstract-Datasets_and_Benchmarks_Track.html). *Advances in Neural Information Processing Systems*.
- **Shunyu Yao et al.** (2023). [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://doi.org/10.48550/arXiv.2305.10601).
- **Shunyu Yao et al.** (2023). [ReAct: Synergizing Reasoning and Acting in Language Models](https://doi.org/10.48550/arXiv.2210.03629).
- **Yangyang Yu et al.** (2024). [FinCon: A Synthesized LLM Multi-Agent System with Conceptual Verbal Reinforcement for Enhanced Financial Decision Making](https://doi.org/10.48550/arXiv.2407.06567).
- **Yangyang Yu et al.** (2025). [Finmem: A performance-enhanced llm trading agent with layered memory and character design](https://ieeexplore.ieee.org/abstract/document/11112648/). *IEEE Transactions on Big Data*.
- **Tianjiao Zhao et al.** (2025). [AlphaAgents: Large Language Model based Multi-Agents for Equity Portfolio Constructions](https://doi.org/10.48550/arXiv.2508.11152).
