# 第 4 章：基本面数据与另类数据

本章把时点正确性从原则落实为工程纪律。重述、修订申报、分类标准漂移和公司行动都可能在不易察觉的情况下把未来信息泄漏进回测。本章通过双时态存储、as-of 查询和针对不同数据源的权威时间戳规则，给出防止这类泄漏的实务方法。基本面数据流水线是否可靠，最终取决于它能否正确判断历史时点上的信息可用性。

## 学习目标

* 解释为什么时点正确性和实体一致性是基本面数据与另类数据的核心工程约束。
* 为容易发生修订的金融数据集实现双时态存储和 as-of 查询模式。
* 使用 SEC EDGAR 和 XBRL 申报历史构建时点正确的公司基本面数据流水线。
* 使用确定性、概率式和基于 embedding 的解析方法，设计具有时间有效性的实体、证券和合约映射流程，并设置适当的 QA 门禁。
* 对宏观、商品和链上数据应用时点对齐规则，包括发布时间戳、数据版本、合约映射和最终性政策。
* 从增量信号、数据质量、法律与合规风险，以及商业或工程可行性等方面评估另类数据集。
* 抽取、清洗并存储 SEC 申报文本，形成可审计、时点正确的语料库，供下游 NLP 特征工程使用。

## 章节结构

### 4.1 时点数据流水线

本节把时点正确性从原则落实为工程纪律。重述、修订申报、分类标准漂移和公司行动都可能在不易察觉的情况下把未来信息泄漏进回测。本节通过双时态存储、as-of 查询和针对不同数据源的权威时间戳规则，给出防止这类泄漏的实务方法。基本面数据流水线是否可靠，最终取决于它能否正确判断历史时点上的信息可用性。

- [`01_academic_characteristics`](01_academic_characteristics.ipynb)：介绍 Chen-Pelger-Zhu（2020）学术数据集。该数据集包含约 120 万条 stock-month 观测和 46 个公司特征，为资产定价 ML 模型比较提供标准化 benchmark。匿名化设计使读者无需 WRDS 权限也能开展可复现研究。

### 4.2 实体解析与映射

如果发行人、证券和合约身份没有随时间正确解析，多源金融研究就会失效。本节从确定性连接出发，依次介绍模糊匹配、基于 embedding 的匹配和 QA 控制，同时强调实体解析不只是名称匹配，而是资本结构不同层级之间具有时间有效性的映射问题。一次错误连接就可能污染整条研究流水线。

- [`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)：演示 EdgarTools，这是用于交互式 SEC EDGAR 分析的高级 Python 库。EdgarTools 适合公司检索、财务报表抽取，以及处理 Form 4、13F 等结构化申报数据。
- [`03_sec_form4_insider_transactions`](03_sec_form4_insider_transactions.ipynb)：演示 SEC Form 4 内部人交易申报的解析与分析。Form 4 必须在内部人交易后的两个工作日内提交，因此可用于识别知情交易活动。
- [`04_sec_xbrl_fundamentals`](04_sec_xbrl_fundamentals.ipynb)：从 SEC EDGAR XBRL API 获取季度基本面数据，供后续第 6 章的因子工程使用。
- [`05_entity_resolution`](05_entity_resolution.ipynb)：实体解析是多源数据整合的关键问题。合并任何数据前，都必须把 `IBM Corp` 和 `International Business Machines` 等不同现实名称正确映射到同一个唯一证券标识符。

### 4.3 跨资产类别的基本面数据

本节把基本面的概念从股票扩展到宏观数据、商品和加密资产。虽然不同资产类别的发布机制和可交易工具各不相同，但都必须遵守同样的 PIT 纪律。读者将了解权威时间戳、修订历史、合约映射和区块链最终性如何随资产类别变化，并建立一套可用于不同领域的时间一致特征框架。

- [`06_fred_macro_eda`](06_fred_macro_eda.ipynb)：初步接触 Federal Reserve Economic Data（FRED）数据库中的宏观经济时间序列。正确处理混合频率数据，是构建时点正确特征的关键。
- [`07_macro_data_alignment`](07_macro_data_alignment.ipynb)：宏观经济数据会给交易模型带来特殊困难，包括不同发布频率（月度 CPI、周度失业金申请、季度 GDP）、修订历史和时点正确性要求。本 Notebook 使用预先下载的 FRED 数据，演示如何为日频交易模型对齐多频宏观数据。
- [`08_futures_positioning`](08_futures_positioning.ipynb)：演示如何获取 CFTC Commitment of Traders（COT）数据，以跟踪期货市场中的机构持仓。COT 报告按周提供交易者持仓快照，可为期货策略和逆向指标提供有价值的情绪信号。

### 4.4 另类数据：从评估到集成

本节把另类数据视为获取与工程决策，而不是一个流行概念。评估框架覆盖增量信号、数据质量、法律风险和运维成本，并说明许多数据集并不是缺乏信息，而是无法经受辩护、复现或部署。多数另类数据错误代价高昂，但可以预见和避免。

- [`09_onchain_fundamentals`](09_onchain_fundamentals.ipynb)：数字资产具有前所未有的透明度，所有交易都公开且可验证。这种“彻底透明”使研究者能够分析传统市场无法观测的协议指标和生态健康状况。
- [`10_institutional_holdings_13f`](10_institutional_holdings_13f.ipynb)：演示如何使用 SEC 官方 bulk data set 处理 Form 13F 机构持仓。管理合格证券规模超过 1 亿美元的机构投资管理人必须按季度披露股票持仓，因此这些数据可用于跟踪“聪明钱”仓位。
- [`11_defi_tvl_evaluation`](11_defi_tvl_evaluation.ipynb)：使用真实的 DeFi Llama Total Value Locked（TVL）指标，演示严格的另类数据评估框架。分析不止停留在理论清单，而是计算实际信号质量、评估真实数据缺口，并判断这一免费数据集是否值得集成进交易流水线。
- [`12_kalshi_prediction_markets`](12_kalshi_prediction_markets.ipynb)：Kalshi 是美国首个受 CFTC 监管的预测市场，提供与经济、市场和政策事件相关的二元合约。本 Notebook 加载真实 Kalshi OHLCV 数据，并演示如何为 ML 特征工程和市场状态识别构建事件概率指标。
- [`13_polymarket_prediction_markets`](13_polymarket_prediction_markets.ipynb)：Polymarket 是全球交易量最大的预测市场，在 Polygon 区块链上运行并使用 USDC 结算。本 Notebook 从集中式数据流水线加载预先下载的 Polymarket OHLCV 数据，再与前一个 Notebook 的 Kalshi 数据比较，说明两个平台在流动性、定价和市场结构上的差异。

### 4.5 案例研究：用于 NLP 特征的文本数据

本节提供一条把 SEC 申报文本转化为模型可用语料库的具体流水线，重点处理文档选择、章节抽取、清洗和时点正确的存储。这里有意停在特征化之前，使后续 NLP 章节继续构建前，工程基础已经清晰。只有抽取和存储层可审计且时间正确，文本特征才具备可信度。

- [`14_text_data_extraction`](14_text_data_extraction.ipynb)：公司申报中包含大量锁在非结构化文本里的有价值信息。本 Notebook 演示如何从 10-K 和 10-Q 中抽取并结构化高价值文本块（MD&A、Risk Factors），生成可供后续章节开展 NLP 分析的干净数据集。

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 04_fundamental_alternative_data/<notebook>.py

# 测试模式（通过 Papermill 使用缩减数据）
uv run pytest tests/test_notebooks.py -v -k "04_fundamental_alternative_data"
```

### 必需环境变量

第 4 章的部分 Notebook 会访问外部 API，因此需要凭证或身份标识 header：

- `EDGAR_IDENTITY`：SEC EDGAR 要求使用 `"<Name> <email>"` 格式的 `User-Agent`，例如 `"ML4T Research stefan@applied-ai.com"`。`02_sec_filing_explorer`、`03_sec_form4_insider_transactions`、`04_sec_xbrl_fundamentals`、`10_institutional_holdings_13f` 和 `14_text_data_extraction` 都需要该变量。
- `FRED_API_KEY`：只在实时下载 FRED 数据时需要。`06_fred_macro_eda` 和 `07_macro_data_alignment` 在 Notebook 执行时使用仓库内的 parquet 快照，不需要该变量。

第 4 章所有 Notebook 均可在 20 秒内完成，峰值内存低于 4 GB，因此没有需要单独说明的长时间运行或高内存任务。
