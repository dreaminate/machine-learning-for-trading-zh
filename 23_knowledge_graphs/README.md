<a id="chapter-23-knowledge-graphs-for-financial-ai"></a>

# 第 23 章：金融 AI 知识图谱

向量检索让基于证据的金融问答变得实用，但相似度搜索仍然是在孤立片段上进行。依赖
所有权链、供应商网络、传染路径或关系变化时间的问题，需要明确的结构，而非对文本
进行模糊匹配。知识图谱将实体表示为节点、将关系表示为带类型的边，并将来源信息作为
属性，使分析查询能够沿图遍历、审计并复用数据。

本章介绍如何通过规范的构建、查询、特征工程和评估，让金融知识图谱发挥实用价值，
而非停留在新奇概念。它将图构建视为治理问题（身份、模式、来源），介绍 Graph RAG
作为确定性关系检索的方法，将图结构转化为防泄漏的机器学习特征，把统计金融网络
研究与显式知识图谱工作流联系起来，并以三时间戳模型及确保系统可审计的工程选择
收尾。

<a id="learning-objectives"></a>

## 学习目标

- 区分真正需要图结构的金融问题与适合使用表格数据库或向量检索的问题。
- 设计紧凑、类型明确、可审计的金融知识图谱，确保实体身份稳定、关系词汇有限，并
  记录边级别的来源信息。
- 构建和验证 LLM 辅助的信息抽取流程，将披露信息转换为可重放的图对象，同时控制
  模式一致性、重复和时间一致性。
- 解释 Graph RAG 与向量检索的区别，并通过受约束的文本到查询生成和确定性的数据库
  执行，构建安全的关系查询工作流。
- 将图结构转换为防泄漏的机器学习特征，包括拓扑、拥挤度、集中度和跨图交互项。
- 在预测、投资组合构建和风险分析中，务实评估显式知识图谱、统计金融网络和学得的
  图表示。
- 应用三时间戳框架和披露时间截断规则，防止图查询、特征生成和回测中的时间泄漏。
- 为面向生产的金融系统，在图数据库、本体范围、查询安全和模式演进方面作出稳健的
  工程选择。

<a id="chapter-sections"></a>

## 章节内容

| #    | 标题 | 核心思想 |
|------|--------------------------------------------------|------------------------------------------------------------------------------------------------------------|
| 23.1 | 关系结构如何揭示金融洞见 | 当问题涉及多跳关系、结构拥挤或关系随时间演进时，图结构才能体现其额外开销的价值。 |
| 23.2 | 构建金融知识图谱 | 通过 LLM 抽取以及身份、模式和来源约定，使图谱可重放、可审计。 |
| 23.3 | Graph RAG：确定性关系推理 | 五阶段架构：将关系逻辑交由数据库执行，将语言生成交由 LLM 完成。 |
| 23.4 | 从图结构到机器学习特征 | 将中心性、拥挤度、共同持仓和跨图交互转化为下游模型使用的表格特征。 |
| 23.5 | 金融网络：从相关性到投资组合 | 介绍经典最小生成树和相关网络方法如何补充显式知识图谱，以及 GNN 在实践中的位置。 |
| 23.6 | 时间完整性与防泄漏评估 | 三时间戳模型（事件、披露、抽取）和确保特征符合截断时点的流程。 |
| 23.7 | 构建适合知识图谱的流程：工程决策 | 面向生产的引擎选择、本体范围、文本到 Cypher 的安全和模式版本管理。 |

<a id="notebooks"></a>

## Notebook 列表

<a id="graph-construction"></a>

### 图构建

| Notebook | 内容 |
|----------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| [`01_sp100_sec_download`](01_sp100_sec_download.ipynb) | 从 SEC EDGAR 加载和检查 S&P 100 公司的 10-K 和 8-K 申报文件，在图抽取前验证覆盖范围和文本质量。 |
| [`02_supply_chain_kg_construction`](02_supply_chain_kg_construction.ipynb) | 使用 Qwen2.5-7B 从 10-K 申报文件中抽取供应商、客户和竞争者关系，解析实体，将三元组加载至 Neo4j，并可视化供应链图。 |
| [`05_institutional_holdings_kg`](05_institutional_holdings_kg.ipynb) | 根据 EDGAR 13F 申报文件构建机构持仓属性图，演示共同持仓和拥挤度查询，并计算 Jaccard 共同持仓相似度。 |
| [`08_8k_event_extraction`](08_8k_event_extraction.ipynb) | 使用 FinReflectKG CheckRules 校验 SEC 8-K 中抽取的结构化事件四元组，规范化实体格式，将仍不符合模式的数据暂存，并以可重放的运行标识将事件图加载到 Neo4j。 |

<a id="retrieval-and-evaluation"></a>

### 检索与评估

| Notebook | 内容 |
|----------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| [`03_graph_rag_qa`](03_graph_rag_qa.ipynb) | 在 13F 持仓图上实现受控的文本转 Cypher 问答，对生成的每条查询强制执行只读模式验证、时间约束和行数限制。 |
| [`04_rag_comparison_benchmark`](04_rag_comparison_benchmark.ipynb) | 在真实 13F 持仓数据上比较图检索与基于嵌入的检索，并衡量直接查找和多实体问题的证据召回率与检索 token 成本。 |

<a id="graph-derived-features-and-networks"></a>

### 图衍生特征与网络

| Notebook | 内容 |
|----------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| [`09_knowledge_graph_features`](09_knowledge_graph_features.ipynb) | 将供应链拓扑特征（PageRank、中介中心性、HHI）与 13F 拥挤度及跨图交互结合，生成可用于梯度提升模型的表格特征矩阵。 |
| [`10_network_portfolio_construction`](10_network_portfolio_construction.ipynb) | 根据美国股票构建相关网络和最小生成树，按中心性对资产排序、构建网络分散化投资组合，并运行传染模拟。 |
| [`06_gnn_feature_engineering`](06_gnn_feature_engineering.ipynb) | 在股票相关网络上训练简化版 GAT 以生成关系嵌入，并将仅含表格特征的岭回归与拼接学得嵌入的混合模型进行比较。 |

<a id="temporal-integrity"></a>

### 时间完整性

| Notebook | 内容 |
|----------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| [`07_dynamic_kg_temporal`](07_dynamic_kg_temporal.ipynb) | 通过区分事件时间、披露时间和抽取时间，从 8-K 事件图构建防泄漏的时间快照，再衡量关系变化和中心性漂移，并验证截断后信息未泄漏。 |

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录运行
uv run python 23_knowledge_graphs/<notebook>.py

# 测试模式（通过 Papermill 减少数据量）
uv run pytest tests/test_chapter_notebooks.py -v -k "23_knowledge_graphs"

# 无界面模式（不显示图形）
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 23_knowledge_graphs/<notebook>.py
```

运行 `02_supply_chain_kg_construction`、`05_institutional_holdings_kg`、
`08_8k_event_extraction`、`03_graph_rag_qa` 和 `07_dynamic_kg_temporal` 需要启动 Neo4j。
供应链和 8-K 流程中的本地 LLM 抽取通过兼容 vLLM 的端点调用 Qwen2.5-7B。

<a id="dependencies"></a>

## 依赖

**上游依赖**

- 第 4 章（基本面与另类数据）：13F 机构持仓加载器
- 第 10 章（文本特征工程）：命名实体识别和申报文件解析模式
- 第 22 章（金融研究中的 RAG）：检索增强生成基础

**下游依赖**

- 第 12 章（表格数据高级模型）：使用跨图特征
- 第 14 章（潜在因子模型）：使用共同持仓和拥挤度特征
- 第 24 章（自主智能体）：使用结构化检索、记忆和证据跟踪

**本章专用库**

- `neo4j`：图数据库驱动（Cypher 客户端）
- `networkx`：图分析和最小生成树构建
- `torch_geometric`：图注意力网络实现
- `edgartools`：SEC EDGAR 申报文件摄取
- `sentence-transformers`：RAG 比较中的嵌入基线

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**进阶**

- [作为结构性风险信号的图中心性](https://ml4trading.io/primer/graph-centrality-as-a-structural-risk-signal/)

**高级**

- [统计金融网络与过滤相关图](https://ml4trading.io/primer/statistical-financial-networks-and-filtered-correlation-graphs/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Abhinav Arun et al.** (2025). [FinReflectKG -- MultiHop: Financial QA Benchmark for Reasoning with Knowledge Graph Evidence](https://doi.org/10.48550/arXiv.2510.02906).
- **Abhinav Arun et al.** (2025). [FinReflectKG: Agentic Construction and Evaluation of Financial Knowledge Graphs](https://doi.org/10.1145/3768292.3770363). *Association for Computing Machinery*.
- **Andrew G. Haldane and Robert M. May** (2011). [Systemic risk in banking ecosystems](https://doi.org/10.1038/nature09659). *Nature*.
- **Boci Peng et al.** (2024). [Graph Retrieval-Augmented Generation: A Survey](https://doi.org/10.48550/arXiv.2408.08921).
- **Chanyeol Choi et al.** (2025). [FinDER: Financial Dataset for Question Answering and Evaluating Retrieval-Augmented Generation](https://doi.org/10.48550/arXiv.2504.15800).
- [Connected Stocks - ANTÓN - 2014 - The Journal of Finance - Wiley Online Library](https://onlinelibrary.wiley.com/doi/10.1111/jofi.12149?saml_referrer).
- **Darren Edge et al.** (2025). [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://doi.org/10.48550/arXiv.2404.16130).
- **Dawei Cheng et al.** (2020). [Knowledge Graph-based Event Embedding Framework for Financial Quantitative Investments](https://doi.org/10.1145/3397271.3401427). *Association for Computing Machinery*.
- **Gautier Marti et al.** (2021). [A Review of Two Decades of Correlations, Hierarchies, Networks and Clustering in Financial Markets](https://doi.org/10.1007/978-3-030-65459-7_10). *Springer International Publishing*.
- **Gueorgui S. Konstantinov and Frank J. Fabozzi** (2025). [When Factors Collide: Mapping Causal Spillovers across Global Asset Networks](https://doi.org/10.3905/jpm.2025.1.795). *The Journal of Portfolio Management*.
- **Gueorgui S. Konstantinov et al.** (2023). [Financial Networks and Portfolio Management](https://doi.org/10.3905/jpm.2023.1.525). *The Journal of Portfolio Management*.
- **Mark Weber et al.** (2019). [Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics](https://doi.org/10.48550/arXiv.1908.02591).
- **Natthawut Kertkeidkachorn et al.** (2023). [FinKG: A Core Financial Knowledge Graph for Financial Analysis](https://doi.org/10.1109/ICSC56153.2023.00020).
- **Patrick Lewis et al.** (2021). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://doi.org/10.48550/arXiv.2005.11401).
- **Petar Veličković et al.** (2018). [Graph Attention Networks](https://doi.org/10.48550/arXiv.1710.10903).
- **R. N. Mantegna** (1999). [Information and hierarchical structure in financial markets](https://doi.org/10.1016/S0010-4655(99)00302-1). *Computer Physics Communications*.
- **Robin Greenwood and David Thesmar** (2011). [Stock price fragility](https://doi.org/10.1016/j.jfineco.2011.06.003). *Journal of Financial Economics*.
- **Rui Miao et al.** (2019). [A Dynamic Financial Knowledge Graph Based on Reinforcement Learning and Transfer Learning](https://doi.org/10.1109/BigData47090.2019.9005691).
- **Samreen Zehra et al.** (2021). [Financial Knowledge Graph Based Financial Report Query System](https://doi.org/10.1109/ACCESS.2021.3077916). *IEEE Access*.
- **Sarah Elhammadi et al.** (2020). [A High Precision Pipeline for Financial Knowledge Graph Construction](https://doi.org/10.18653/v1/2020.coling-main.84). *International Committee on Computational Linguistics*.
- **Thomas N. Kipf and Max Welling** (2017). [Semi-Supervised Classification with Graph Convolutional Networks](https://doi.org/10.48550/arXiv.1609.02907).
- **William L. Hamilton et al.** (2018). [Inductive Representation Learning on Large Graphs](https://doi.org/10.48550/arXiv.1706.02216).
- **Xiaohui Victor Li and Francesco Sanna Passino** (2024). [FinDKG: Dynamic Knowledge Graphs with Large Language Models for Detecting Global Trends in Financial Markets](https://doi.org/10.1145/3677052.3698603). *Association for Computing Machinery*.
