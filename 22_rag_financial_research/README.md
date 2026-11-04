<a id="chapter-22-rag-for-financial-research"></a>

# 第 22 章：金融研究中的 RAG

当从业者的任务从固定标签预测转向开放式分析时，仅靠文本分类已不足以完成工作。本章将 LLM 定位为一种能力转变：从提取特征转向回答分析师式问题；同时指出，幻觉是金融应用中的核心障碍。这一问题关系到本章的核心主张：只有以可核验证据为依据，而非将生成式 AI 当作无所不知的预言者，它才适用于高风险金融场景。

<a id="learning-objectives"></a>

## 学习目标

- 解释为何未经证据支撑的 LLM 在金融中不可接受，以及检索增强生成为何是核心架构方案
- 设计金融 RAG 流程，涵盖文档摄取、检索和有依据的生成，包括结构感知解析、分块、元数据、嵌入和引文支持
- 比较通用和领域专用嵌入模型，并使用实用检索指标和延迟权衡评估其在目标语料上的检索质量
- 构建融合语义搜索、词法搜索、元数据筛选和重排序的检索栈，以提高金融文档检索的精确率和召回率
- 使用约束式提示、引文检查和工具核验的计算，使生成答案更忠于证据、可审计且数值可靠
- 通过区分检索、上下文、综合、计算和拒答错误来诊断 RAG 故障，并针对性评估、改进各个组件
- 区分金融应用何时应采用 RAG、何时应微调，并解释 RAG 如何作为更广泛智能体工作流中的一种工具

<a id="sections"></a>

## 章节

<a id="221-from-feature-extraction-to-generation"></a>

### 22.1 从特征提取到生成

当从业者的任务从固定标签预测转向开放式分析时，仅靠文本分类已不足以完成工作。本节将 LLM 定位为一种能力转变：从提取特征转向回答分析师式问题；同时指出，幻觉是金融应用中的核心障碍。这一问题关系到本章的核心主张：只有以可核验证据为依据，而非将生成式 AI 当作无所不知的预言者，它才适用于高风险金融场景。

<a id="222-grounding-llms-with-retrieval-augmented-generation"></a>

### 22.2 使用检索增强生成使 LLM 立足于证据

本节介绍 RAG 如何从架构层面应对幻觉，并以清晰的工程术语说明“建立索引、检索、生成”的流程。本节也区分了基线设计看似简单与金融文档生产环境复杂现实之间的差异：朴素流程很快就会失效。这是本章的概念主线：模型的价值不在于它“知道”什么，而在于它能够综合检索到的证据。

<a id="223-intelligent-document-ingestion"></a>

### 22.3 智能文档摄取

本节指出，RAG 的质量在检索前就已决定，取决于如何解析、分块和标注申报文件及相关文档。固定长度分块会破坏表格、标题、时间上下文和引文可追溯性，因此金融语料必须采用结构感知解析、多模态处理和丰富的元数据。摄取质量不佳会悄然损害所有下游环节：语义单元一旦错误，嵌入和提示都无法恢复已经丢失的信息。

- [`01_sec_filing_pipeline`](01_sec_filing_pipeline.ipynb) — 比较两种面向下游 RAG 系统的 SEC 申报文件摄取方法；补充点时筛选和引文溯源所需的元数据。

<a id="224-domain-specific-embeddings"></a>

### 22.4 领域专用嵌入

本节说明通用嵌入为何常常无法满足金融检索的需求，也说明领域适配模型对术语、实体、监管和量化概念为何重要。本节还讨论了实用工程考量，例如基准测试、语料专属评估、向量维度和存储权衡。检索质量不只是表面优化，它决定系统能否找到生成可信答案所需的证据。

- [`02_domain_embeddings_comparison`](02_domain_embeddings_comparison.ipynb) — 比较用于金融文档检索的嵌入模型，使用合成数据。

<a id="225-hybrid-retrieval-and-vector-databases"></a>

### 22.5 混合检索与向量数据库

本节指出，在金融场景中，仅做语义搜索并不够，因为股票代码、申报类型和编码等精确术语都很重要。通过融合向量搜索、词法排序和元数据筛选，本章将混合检索作为实用默认方案，而非高级选配。这样系统才能适应分析师实际使用的各类查询，而不只是对干净的语义改写表现良好。

- [`03_hybrid_retrieval`](03_hybrid_retrieval.ipynb) — 演示结合交叉编码器数据的混合检索。

<a id="226-re-ranking-and-constraint-based-prompting"></a>

### 22.6 重排序与约束式提示

本节从寻找候选证据进一步转向生成更精确、可辩护的有据回答。它结合交叉编码器重排序、上下文窗口管理、带引文约束的提示，以及经工具核验的数值计算，使 LLM 成为综合引擎，而非自由发挥的生成器。金融 RAG 的实际可信度取决于此：答案不仅要听起来合理，还要有证据支撑、计算可靠且便于审计。

- [`05_10k_rag_assistant`](05_10k_rag_assistant.ipynb) — 演示用于分析 SEC 10-K 申报文件的生产级 RAG（检索增强生成）系统。主要功能使用 data、documents 和 parquet_documents 数据。

<a id="227-diagnosing-rag-pipeline-bottlenecks"></a>

### 22.7 诊断 RAG 流程瓶颈

本节将 RAG 视为必须度量和调试的系统，而非只通过演示来欣赏的效果。通过区分检索、上下文、综合、计算和拒答故障，本节为评估和迭代提供了实用框架，包括 RAGAs、主张级检查和生产环境可观测性。没有这套诊断视角，团队就无法判断错误回答来自检索、排序、提示还是计算，也就无法系统地改进。

- [`04_ragas_evaluation`](04_ragas_evaluation.ipynb) — 实现面向金融领域的评估工具……
- [`08_rag_security`](08_rag_security.ipynb) — 演示基于文档的金融助手的攻击与防御评估。这对于在不可信或对抗性文档语料上运行的 RAG 系统至关重要。

<a id="228-applications-and-strategic-choices"></a>

### 22.8 应用与策略选择

本节将架构落到具体金融用例上，尤其是 10-K 尽职调查助手和 ESG 分析比较。本节也给出了本章最清晰的策略边界：微调用于可重复的标签生成技能，RAG 则用于基于证据推理不断变化的文档。技术设计选择会转化为组织决策，决定实际要构建哪种 AI 工作流。

- [`05_10k_rag_assistant`](05_10k_rag_assistant.ipynb) — 演示用于分析 SEC 10-K 申报文件的生产级 RAG（检索增强生成）系统。主要功能使用 data、documents 和 parquet_documents 数据。
- [`06_esg_rag_vs_finetune`](06_esg_rag_vs_finetune.ipynb) — 比较两种 ESG（环境、社会和治理）分析方法，使用 finbert_pipeline 数据。
- [`07_institutional_holdings_graph`](07_institutional_holdings_graph.ipynb) — 根据 13F 持仓数据构建机构—股票二部图，并推导共同持仓相似度、机构动量和拥挤度信号，用于 alpha 研究。

<a id="229-introducing-agentic-frameworks"></a>

### 22.9 引入智能体框架

本节将 RAG 定位为更广泛、多步骤智能体工作流中的一种工具，而非最终形态。它介绍控制器、工具和记忆模式，并说明有据的文档检索如何融入更大的架构；该架构还可以使用代码、API 和数据库。这为从带引文的问答迈向目标导向的分析工作流铺路，同时保留证据落地作为核心控制机制。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录运行
uv run python 22_rag_financial_research/<notebook>.py

# 测试模式（通过 Papermill 减少数据量）
uv run pytest tests/test_chapter_notebooks.py -v -k "22_rag_financial_research"
```

<a id="references"></a>

## 参考文献

- **Aditya Kusupati et al.** (2024). [Matryoshka Representation Learning](https://doi.org/10.48550/arXiv.2205.13147).
- **Alejandro Lopez-Lira** (2023). [Risk Factors That Matter: Textual Analysis of Risk Disclosures for the Cross-Section of Returns](https://doi.org/10.2139/ssrn.3313663).
- **Alejandro Lopez-Lira and Yuehua Tang** (2025). [Can ChatGPT Forecast Stock Price Movements? Return Predictability and Large Language Models](https://doi.org/10.48550/arXiv.2304.07619).
- **Alejandro Lopez-Lira et al.** (2025). [The Memorization Problem: Can We Trust LLMs' Economic Forecasts?](https://doi.org/10.2139/ssrn.5217505).
- **Allen Huang et al.** (2020). [FinBERT—A Deep Learning Approach to Extracting Textual Information](https://doi.org/10.2139/ssrn.3910214). *SSRN Electronic Journal*.
- **Ashish Vaswani et al.** (2017). [Attention Is All You Need](http://arxiv.org/abs/1706.03762). *arXiv:1706.03762 [cs]*.
- **Chanyeol Choi et al.** (2025). [FinDER: Financial Dataset for Question Answering and Evaluating Retrieval-Augmented Generation](https://doi.org/10.48550/arXiv.2504.15800).
- **Dongyu Ru et al.** (2024). [RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation](https://doi.org/10.48550/arXiv.2408.08067).
- **Gordon V. Cormack et al.** (2009). [Reciprocal rank fusion outperforms condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114). *Association for Computing Machinery*.
- **Guido Baltussen et al.** (2025). [Natural Language Processing for Asset Managers: Turning Text into Alpha](https://doi.org/10.3905/jpm.2025.1.784). *The Journal of Portfolio Management*.
- **Hoyoung Lee et al.** (2025). [Your AI, Not Your View: The Bias of LLMs in Investment Analysis](https://doi.org/10.48550/arXiv.2507.20957).
- **Hugo Bowne-Anderson** (2025). [Stop Building AI Agents: Use Smarter LLM Workflows](https://decodingml.substack.com/p/stop-building-ai-agents).
- **Jason Wei et al.** (2023). [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://doi.org/10.48550/arXiv.2201.11903).
- **Lingyun Zhao et al.** (2020). [A BERT based Sentiment Analysis and Key Entity Detection Approach for Online Financial Texts](http://arxiv.org/abs/2001.05326). *arXiv:2001.05326 [cs]*.
- **Luyu Gao et al.** (2022). [Precise Zero-Shot Dense Retrieval without Relevance Labels](https://doi.org/10.48550/arXiv.2212.10496).
- **Manuel Faysse et al.** (2025). [ColPali: Efficient Document Retrieval with Vision Language Models](https://doi.org/10.48550/arXiv.2407.01449).
- **Nelson F. Liu et al.** (2023). [Lost in the Middle: How Language Models Use Long Contexts](https://doi.org/10.48550/arXiv.2307.03172).
- **Nils Reimers and Iryna Gurevych** (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](http://arxiv.org/abs/1908.10084). *arXiv:1908.10084 [cs]*.
- **Orion Weller et al.** (2025). [On the Theoretical Limitations of Embedding-Based Retrieval](https://doi.org/10.48550/arXiv.2508.21038).
- **Patrick Lewis et al.** (2021). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://doi.org/10.48550/arXiv.2005.11401).
- **Preetha Saha et al.** (2025). [Large Language Model Agents for Investment Management: Foundations, Benchmarks, and Research Frontiers](https://doi.org/10.2139/ssrn.5447274).
- **Qianqian Xie et al.** (2023). [Pixiu: A large language model, instruction data and evaluation benchmark for finance](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6a386d703b50f1cf1f61ab02a15967bb-Abstract-Datasets_and_Benchmarks.html). *arXiv preprint arXiv:2306.05443*.
- **Qianqian Xie et al.** (2024). [Finben: A holistic financial benchmark for large language models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/adb1d9fa8be4576d28703b396b82ba1b-Abstract-Datasets_and_Benchmarks_Track.html). *Advances in Neural Information Processing Systems*.
- **Rodrigo Nogueira and Kyunghyun Cho** (2020). [Passage Re-ranking with BERT](https://doi.org/10.48550/arXiv.1901.04085).
- **Shahul Es et al.** (2025). [Ragas: Automated Evaluation of Retrieval Augmented Generation](https://doi.org/10.48550/arXiv.2309.15217).
- **Shunyu Yao et al.** (2023). [ReAct: Synergizing Reasoning and Acting in Language Models](https://doi.org/10.48550/arXiv.2210.03629).
- **Stephen Robertson and Hugo Zaragoza** (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019). *Found. Trends Inf. Retr.*.
- **Tim Loughran and Bill Mcdonald** (2011). [When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks](https://doi.org/10.1111/j.1540-6261.2010.01625.x). *The Journal of Finance*.
- **Xu Liu et al.** (2024). [Moirai-MoE: Empowering Time Series Foundation Models with Sparse Mixture of Experts](https://doi.org/10.48550/arXiv.2410.10469).
- **Yangyang Yu et al.** (2024). [FinCon: A Synthesized LLM Multi-Agent System with Conceptual Verbal Reinforcement for Enhanced Financial Decision Making](https://doi.org/10.48550/arXiv.2407.06567).
- **Yaxuan Kong et al.** (2024). [Large Language Models for Financial and Investment Management: Models, Opportunities, and Challenges](https://doi.org/10.3905/jpm.2024.1.646). *The Journal of Portfolio Management*.
- **Yixuan Tang and Yi Yang** (2025). [FinMTEB: Finance Massive Text Embedding Benchmark](https://doi.org/10.48550/arXiv.2502.10990).
- **Ziang Fang and Jason Moore** (2025). What AI Can (and Can't Yet) Do for Alpha.
