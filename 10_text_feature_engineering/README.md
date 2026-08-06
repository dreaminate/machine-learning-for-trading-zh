# 第 10 章：文本特征工程

本章介绍使大规模金融文本分析成为可能的基线方法：lexicon、bag-of-words 和 TF-IDF。这些方法仍然有用，但不足以处理现代交易用途。它们速度快、可解释，也便于适配领域，但无法表示上下文、同义关系、否定，以及同一词语在不同用法中的含义变化。

<p align="center">
  <img src="../assets/chapter_figures/figure_10_1_nlp_feature_engineering_evolution.jpeg" width="760" alt="NLP 特征工程的演进路径">
</p>

<p align="center"><em>金融文本特征已经从词典和 bag-of-words，演进到 BERT 与 FinBERT 等上下文 Transformer 表示。</em></p>

## 学习目标

- 从每种表示保留和丢失的信息角度，区分 lexical features、static embeddings、sequential models 和 Transformers。
- 解释 Transformer self-attention 如何产生 contextual embeddings，以及为什么它能解决早期 NLP 方法的关键限制，包括一词多义和长距离依赖。
- 应用实用金融 NLP 工作流：组合预训练 checkpoint、必要时做领域适配，并针对分类或抽取任务进行 task fine-tuning。
- 使用 point-in-time 安全的时间戳、model cutoffs 和聚合规则，设计由文本派生的特征，例如 sentiment、narrative surprise 或 structured event signals。
- 使用 horizon-aware diagnostics、coverage-aware analysis 和 event-time alignment 评估文本派生信号，而不是只看 benchmark accuracy。
- 在部署前使用 token-level attribution 和相关诊断，审计、调试并压力测试 NLP 特征。

## 章节结构

### 10.1 词汇与统计模型

本节介绍使大规模金融文本分析成为可能的基线方法：lexicon、bag-of-words 和 TF-IDF。这些方法仍然有用，但不足以处理现代交易用途。它们速度快、可解释，也便于适配领域，但无法表示上下文、同义关系、否定，以及同一词语在不同用法中的含义变化。

### 10.2 静态 Embeddings

本节解释从词频统计迈出的第一次重大进步：从共现关系中学习稠密语义表示。它介绍现代 representation learning 的核心直觉，并说明同一逻辑也能扩展到文本之外，例如从投资组合持仓中学习 asset embedding。同时，本节也说明 static embedding 仍只是中间步骤：金融语境会不断改变词义，因此每个词只用一个向量并不够。

### 10.3 序列模型

本节补上 static embedding 与 Transformer 之间的桥梁，解释 RNN 和 LSTM 解决了什么、仍有哪些问题，以及该领域为什么继续演进。长距离依赖、顺序计算和扩展性一旦成为瓶颈，Transformer-style attention 就不再只是技术尝试，而会成为实务默认选择。

### 10.4 Transformers

这是本章关于模型架构的概念中心。本节解释 self-attention、multi-head attention、positional encoding、BERT-style encoder、金融专用 checkpoint，以及 domain adaptation、fine-tuning 和模型选择在实务中的后果。内容从一般 NLP 发展史转向真正支持金融文本分类、embedding generation 和 representation-based feature engineering 的现代工具。

### 10.5 现代特征提取工作流

这是本章真正的实务核心。即使文本模型本身表现很好，如果时间戳、实体解析、修订、聚合规则、模型训练 cutoff 和评估协议没有满足 point-in-time 安全要求，它仍不是可交易信号。本节还把表示模型连接到 sentiment、narrative surprise、topic exposure、structured event extraction 和可解释诊断等真实特征家族，使 NLP 从 benchmark 练习转化为适用于系统化交易的研究与生产工作流。

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 10_text_feature_engineering/<notebook>.py

# 测试模式（通过 Papermill 使用缩减数据）
uv run pytest tests/test_notebooks.py -v -k "10_text_feature_engineering"
```

### Docker 镜像拆分（本章专用）

三个 notebook 需要 `ml4t-py312` 镜像，因为 `gensim` 没有 Python 3.14 wheel：

```bash
docker compose --profile py312 run --rm py312 \
  python 10_text_feature_engineering/01_word2vec_training.py
```

| Notebook | 镜像 |
|---|---|
| `01_word2vec_training` | `ml4t-py312`（gensim Word2Vec） |
| `02_asset_embeddings` | `ml4t-py312`（gensim Word2Vec） |
| `03_sentiment_evolution` | `ml4t-py312`（gensim GloVe 加载器） |
| `04_bert_finetuning` | `ml4t-gpu`（建议使用 PyTorch GPU） |
| `05_financial_ner_finetuning` | `ml4t-gpu`（建议使用 PyTorch GPU） |
| `06_finbert_cross_dataset` | `ml4t-gpu`（建议使用 PyTorch GPU） |
| `07_news_return_signals` | `ml4t-gpu`（建议使用 PyTorch GPU） |
| `08_text_feature_evaluation` | `ml4t`（仅用 CPU 计算 IC 与五分位诊断） |
| `09_filing_text_signals` | `ml4t-gpu`（建议使用 PyTorch GPU） |

### 运行时间提示

> `02_asset_embeddings`：约 5-6 分钟（在约 500 个 13F portfolios 上做 gensim skip-gram；CPU-bound）。
>
> `09_filing_text_signals`：GPU 上约 7 分钟（对 S&P-500 MD&A filings 做 FinBERT sentence-level scoring，建议 GPU）。

## 参考文献

- **Rajeev Bhargava et al.** (2023). [Quantifying Narratives and Their Impact on Financial Markets](https://doi.org/10.3905/jpm.2023.1.472). *The Journal of Portfolio Management*.
- **Jacob Devlin et al.** (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://doi.org/10.18653/v1/N19-1423). *Association for Computational Linguistics*.
- **Allen Huang et al.** (2020). [FinBERT—A Deep Learning Approach to Extracting Textual Information](https://doi.org/10.2139/ssrn.3910214). *SSRN Electronic Journal*.
- **Tim Loughran and Bill Mcdonald** (2011). [When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks](https://doi.org/10.1111/j.1540-6261.2010.01625.x). *The Journal of Finance*.
- **Tim Loughran and Bill McDonald** (2020). [Textual Analysis in Finance](https://doi.org/10.1146/annurev-financial-012820-032249). *Annual Review of Financial Economics*.
- **Scott M Lundberg et al.** (2017). [A Unified Approach to Interpreting Model Predictions](http://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions.pdf). *Curran Associates, Inc.*.
- **Tomas Mikolov et al.** (2013). [Efficient estimation of word representations in vector space](http://arxiv.org/abs/1301.3781). *arXiv preprint arXiv:1301.3781*.
- **Nils Reimers and Iryna Gurevych** (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](http://arxiv.org/abs/1908.10084). *arXiv:1908.10084 [cs]*.
- **Ashish Vaswani et al.** (2017). [Attention Is All You Need](http://arxiv.org/abs/1706.03762). *arXiv:1706.03762 [cs]*.
- **Qianqian Xie et al.** (2024). [Finben: A holistic financial benchmark for large language models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/adb1d9fa8be4576d28703b396b82ba1b-Abstract-Datasets_and_Benchmarks_Track.html). *Advances in Neural Information Processing Systems*.
