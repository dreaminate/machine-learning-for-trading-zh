<a id="chapter-10-text-feature-engineering"></a>

# 第 10 章：文本特征工程

本章介绍使大规模金融文本分析成为可能的基线方法：词典、词袋和 TF-IDF。这些方法仍然有用，但不足以满足现代交易场景的需求。它们速度快、可解释，也便于适配特定领域，但无法表示上下文、同义关系、否定，以及同一词语在不同语境中的含义变化。

<a id="learning-objectives"></a>

## 学习目标

- 根据各类表示保留和丢失的信息，区分词汇特征、静态嵌入、序列模型和 Transformer。
- 解释 Transformer 的 self-attention 如何生成上下文嵌入，以及它为何能够解决早期 NLP 方法的关键局限，包括一词多义和长距离依赖。
- 应用实用的金融 NLP 工作流：组合预训练检查点、按需进行领域适配，并针对分类或抽取任务微调模型。
- 使用满足时点要求的时间戳、模型训练截止时间和聚合规则，设计文本衍生特征，例如情绪、叙事意外程度或结构化事件信号。
- 使用预测期限诊断、覆盖度分析和事件时间对齐评估文本衍生信号，而非仅看基准测试准确率。
- 在部署前使用词元级归因及相关诊断，审计、调试并压力测试 NLP 特征。

<a id="sections"></a>

## 章节结构

<a id="101-lexical-and-statistical-models"></a>

### 10.1 词汇与统计模型

本节介绍使大规模金融文本分析成为可能的基线方法：词典、词袋和 TF-IDF。这些方法仍然有用，但不足以满足现代交易场景的需求。它们速度快、可解释，也便于适配特定领域，但无法表示上下文、同义关系、否定，以及同一词语在不同语境中的含义变化。

<a id="102-static-embeddings"></a>

### 10.2 静态嵌入

本节介绍词频统计之后的一次重大进步：从共现关系中学习稠密语义表示。它阐释现代表示学习的核心思路，并说明这一思路也能扩展到文本之外，例如从投资组合持仓中学习资产嵌入。同时，本节也说明静态嵌入仍只是中间步骤：金融语境会不断改变词义，因此每个词只用一个向量并不足够。

<a id="103-sequential-models"></a>

### 10.3 序列模型

本节补上静态嵌入与 Transformer 之间的知识桥梁，解释 RNN 和 LSTM 解决了哪些问题、仍有哪些局限，以及该领域为何继续演进。一旦长距离依赖、顺序计算和扩展性成为瓶颈，Transformer 式注意力机制就不再只是技术尝试，而会成为实际应用中的默认选择。

<a id="104-transformers"></a>

### 10.4 Transformer 模型

这是本章关于模型架构的概念中心。本节解释 self-attention、多头注意力、位置编码、BERT 式编码器、金融专用检查点，以及领域适配、微调和模型选择在实务中的影响。内容从一般 NLP 发展史转向真正支持金融文本分类、嵌入生成和基于表示的特征工程的现代工具。

<a id="105-the-modern-feature-extraction-workflow"></a>

### 10.5 现代特征提取工作流

这是本章真正的实务核心。即使文本模型本身表现很好，如果时间戳、实体解析、修订、聚合规则、模型训练截止时间和评估协议不符合时点要求，它仍不能成为可交易信号。本节还将表示模型与情绪、叙事意外程度、主题暴露、结构化事件抽取和可解释诊断等实际特征类别联系起来，使 NLP 从基准测试练习转化为适用于系统化交易的研究与生产工作流。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 10_text_feature_engineering/<notebook>.py

# 测试模式（Papermill 会缩减数据量）
uv run pytest tests/test_chapter_notebooks.py -v -k "10_text_feature_engineering"
```

<a id="docker-image-split-chapter-specific"></a>

### 本章专用 Docker 镜像配置

三个 Notebook 需要使用 `ml4t-py312` 镜像，因为 `gensim` 没有适用于 Python 3.14 的 wheel：

```bash
docker compose --profile py312 run --rm py312 \
  python 10_text_feature_engineering/01_word2vec_training.py
```

| Notebook 名称 | 镜像 |
|---|---|
| `01_word2vec_training` | `ml4t-py312`（gensim Word2Vec） |
| `02_asset_embeddings` | `ml4t-py312`（gensim Word2Vec） |
| `03_sentiment_evolution` | `ml4t-py312`（gensim GloVe 加载器） |
| `04_bert_finetuning` | `ml4t-gpu`（建议使用 PyTorch GPU） |
| `05_financial_ner_finetuning` | `ml4t-gpu`（建议使用 PyTorch GPU） |
| `06_finbert_cross_dataset` | `ml4t-gpu`（建议使用 PyTorch GPU） |
| `07_news_return_signals` | `ml4t-gpu`（建议使用 PyTorch GPU） |
| `08_text_feature_evaluation` | `ml4t`（仅用 CPU 计算 IC 和五分位诊断） |
| `09_filing_text_signals` | `ml4t-gpu`（建议使用 PyTorch GPU） |

<a id="runtime-callouts"></a>

### 运行时间参考

> `02_asset_embeddings`：约 5–6 分钟（在约 500 个 13F 投资组合上运行 gensim skip-gram；属于 CPU 计算密集型任务）。
>
> `09_filing_text_signals`：在 GPU 上约 7 分钟（对 S&P 500 MD&A 文件进行 FinBERT 句子级评分，建议使用 GPU）。

<a id="references"></a>

## 参考文献

- **Allen Huang et al.** (2020). [FinBERT—A Deep Learning Approach to Extracting Textual Information](https://doi.org/10.2139/ssrn.3910214). *SSRN Electronic Journal*.
- **Ashish Vaswani et al.** (2017). [Attention Is All You Need](http://arxiv.org/abs/1706.03762). *arXiv:1706.03762 [cs]*.
- **Benjamin Warner et al.** (2024). [Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference](https://arxiv.org/abs/2412.13663v2).
- **Dogu Araci** (2019). [FinBERT: Financial Sentiment Analysis with Pre-trained Language Models](https://doi.org/10.48550/arXiv.1908.10063).
- **Edward J. Hu et al.** (2021). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685v2).
- **Jacob Devlin et al.** (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://doi.org/10.18653/v1/N19-1423). *Association for Computational Linguistics*.
- **Jeffrey Pennington et al.** (2014). [GloVe: Global Vectors for Word Representation](https://doi.org/10.3115/v1/D14-1162). *Association for Computational Linguistics*.
- **Leland Bybee et al.** (2023). [Narrative Asset Pricing: Interpretable Systematic Risk Factors from News Text](https://doi.org/10.1093/rfs/hhad042). *The Review of Financial Studies*.
- **Leland Bybee et al.** (2024). [Business News and Business Cycles](https://doi.org/10.1111/jofi.13377). *The Journal of Finance*.
- **Nils Reimers and Iryna Gurevych** (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](http://arxiv.org/abs/1908.10084). *arXiv:1908.10084 [cs]*.
- **Paul C. Tetlock** (2005). [Giving Content to Investor Sentiment: The Role of Media in the Stock Market](https://doi.org/10.2139/ssrn.685145).
- **Qianqian Xie et al.** (2024). [Finben: A holistic financial benchmark for large language models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/adb1d9fa8be4576d28703b396b82ba1b-Abstract-Datasets_and_Benchmarks_Track.html). *Advances in Neural Information Processing Systems*.
- **Rajeev Bhargava et al.** (2023). [Quantifying Narratives and Their Impact on Financial Markets](https://doi.org/10.3905/jpm.2023.1.472). *The Journal of Portfolio Management*.
- **Scott M Lundberg et al.** (2017). [A Unified Approach to Interpreting Model Predictions](http://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions.pdf). *Curran Associates, Inc.*.
- **Sepp Hochreiter and Jürgen Schmidhuber** (1996). LSTM can solve hard long time lag problems. *MIT Press*.
- **Shijie Wu et al.** (2023). [BloombergGPT: A Large Language Model for Finance](https://arxiv.org/abs/2303.17564v3).
- **Stephen Robertson and Hugo Zaragoza** (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019). *Found. Trends Inf. Retr.*.
- **Tim Loughran and Bill Mcdonald** (2011). [When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks](https://doi.org/10.1111/j.1540-6261.2010.01625.x). *The Journal of Finance*.
- **Tim Loughran and Bill McDonald** (2020). [Textual Analysis in Finance](https://doi.org/10.1146/annurev-financial-012820-032249). *Annual Review of Financial Economics*.
- **Tomas Mikolov et al.** (2013). [Efficient estimation of word representations in vector space](http://arxiv.org/abs/1301.3781). *arXiv preprint arXiv:1301.3781*.
- **Xavier Gabaix et al.** (2025). [Asset Embeddings](https://doi.org/10.3386/w33651).
