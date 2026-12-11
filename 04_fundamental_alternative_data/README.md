<a id="chapter-4-fundamental-and-alternative-data"></a>

# 第 4 章：基本面数据与另类数据

本章把时点正确性从原则落实为工程纪律。重述、修订申报、分类标准漂移和公司行动都可能在不易察觉的情况下把未来信息泄漏进回测。本章通过双时态存储、as-of 查询和针对不同数据源的权威时间戳规则，给出防止这类泄漏的实务方法。基本面数据流水线是否可靠，最终取决于它能否正确判断历史时点上的信息可用性。

<a id="learning-objectives"></a>

## 学习目标

* 解释为什么时点正确性和实体一致性是基本面数据与另类数据的核心工程约束。
* 为容易发生修订的金融数据集实现双时态存储和 as-of 查询模式。
* 使用 SEC EDGAR 和 XBRL 申报历史构建时点正确的公司基本面数据流水线。
* 使用确定性、概率式和基于嵌入表示的解析方法，设计具有时间有效性的实体、证券和合约映射流程，并设置适当的 QA 门禁。
* 对宏观、商品和链上数据应用时点对齐规则，包括发布时间戳、数据版本、合约映射和最终性政策。
* 从增量信号、数据质量、法律与合规风险，以及商业或工程可行性等方面评估另类数据集。
* 抽取、清洗并存储 SEC 申报文本，形成可审计、时点正确的语料库，供下游 NLP 特征工程使用。

<a id="sections"></a>

## 章节结构

<a id="41-the-point-in-time-pipeline"></a>

### 4.1 时点数据流水线

本节把时点正确性从原则落实为工程纪律。重述、修订申报、分类标准漂移和公司行动都可能在不易察觉的情况下把未来信息泄漏进回测。本节通过双时态存储、as-of 查询和针对不同数据源的权威时间戳规则，给出防止这类泄漏的实务方法。基本面数据流水线是否可靠，最终取决于它能否正确判断历史时点上的信息可用性。

- [`01_academic_characteristics`](01_academic_characteristics.ipynb)：读取 Chen、Pelger 和 Zhu（2021）的面板数据：其中包含 50 年的美国股票月度观测值，每行有 46 项秩正态化公司特征和下月超额收益。这份数据免费发布，底层数据通常需要的 WRDS 订阅在此处不需要。本 Notebook 设定数据划分边界和标准化方法，并检查匿名标识符的覆盖范围；`us_firm_characteristics` 案例研究中的所有模型都会使用这些标识符。

<a id="42-entity-resolution-and-mapping"></a>

### 4.2 实体解析与映射

如果发行人、证券和合约身份没有随时间正确解析，多源金融研究就会失效。本节从确定性连接出发，依次介绍模糊匹配、基于嵌入表示的匹配和 QA 控制，同时强调实体解析不只是名称匹配，而是资本结构不同层级之间具有时间有效性的映射问题。一次错误连接就可能污染整条研究流水线。

- [`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)：使用 EdgarTools 库探索 EDGAR：按中央索引键（Central Index Key）查找申报人，按表格类型筛选申报，读取 10-K 的 XBRL 标签中的三张财务报表，并查看一笔 Form 4 交易和一份 Form 13F 持仓报告。
- [`03_sec_form4_insider_transactions`](03_sec_form4_insider_transactions.ipynb)：从原始 XML 解析 Form 4 内部人交易，把抽取出的行与文件中的交易区块逐一核对，并区分反映决策的交易和占交易量大部分的薪酬事件。
- [`04_sec_xbrl_fundamentals`](04_sec_xbrl_fundamentals.ipynb)：读取根据 SEC 的 XBRL Frames API 整理出的季度基本面面板，测量申报距对应期末多久发布，并构建 as-of 查询，只返回指定日期前已公开的信息。
- [`05_entity_resolution`](05_entity_resolution.ipynb)：演示名称到标识符映射的三个阶段：按标识符合并连接、模糊字符串评分和句子嵌入。两种名称匹配方法在同一组标注数据上评分；模糊匹配的接受阈值也在这组数据上测试，以便根据实测的精确率和召回率确定，而不是凭经验设定。

<a id="43-fundamentals-across-the-asset-class-spectrum"></a>

### 4.3 跨资产类别的基本面数据

本节把基本面的概念从股票扩展到宏观数据、商品和加密资产。虽然不同资产类别的发布机制和可交易工具各不相同，但都必须遵守同样的 PIT 纪律。读者将了解权威时间戳、修订历史、合约映射和区块链最终性如何随资产类别变化，并建立一套可用于不同领域的时间一致特征框架。

- [`06_fred_macro_eda`](06_fred_macro_eda.ipynb)：初步探索 FRED 宏观面板，查看各行使用的时间网格，并从已经把所有数值向前填充到日频网格的文件中，恢复每个序列的发布频率。
- [`07_macro_data_alignment`](07_macro_data_alignment.ipynb)：将每条宏观观测的日期从所度量的时期，改为可以假定其已公开的日期。该日期根据各机构发布安排的最晚时间确定；随后按此日期进行 as-of 连接，重建日频面板。剩余的修订用首次发布值存档来衡量，因为记录时间戳只能提供这部分校正信息。
- [`08_futures_positioning`](08_futures_positioning.ipynb)：把 CFTC 每周发布的交易者持仓报告转化为持仓信号：解析共享同一产品代码的多个合约市场，按各自年份标准化净持仓，并将报告连接到交易时段。由于报告本身没有时间戳，这里故意把假定可用日期设在发布时间之后。

<a id="44-understanding-alternative-data"></a>

### 4.4 理解另类数据

本节把另类数据视为获取与工程决策，而不是一个流行概念。评估框架覆盖增量信号、数据质量、法律风险和运维成本，并说明许多数据集并不是缺乏信息，而是无法经受辩护、复现或部署。多数另类数据错误代价高昂，但可以预见和避免。

- [`09_onchain_fundamentals`](09_onchain_fundamentals.ipynb)：将总锁仓价值（TVL）作为去中心化金融中最接近基本面的一项指标，检验它能否预测以太币收益。分析重点是说明：对于月度预测期限，一年日频观测能提供的信息有多有限。这也是诚实评估另类数据时常见的结论。
- [`10_institutional_holdings_13f`](10_institutional_holdings_13f.ipynb)：读取整整一个季度的 Form 13F 申报，涉及约 7,000 名管理人的数百万个持仓，并先完成汇总前所需的筛查：每位管理人只保留一份申报，剔除数字内部矛盾的申报，并始终按标识符而不是手工输入的名称分组。
- [`11_defi_tvl_evaluation`](11_defi_tvl_evaluation.ipynb)：使用一个真实数据集执行另类数据的四项评估：信号、数据、法律和商业可行性。将可能单独导致否决的问题与只影响排序的问题分开，并根据未通过的门槛作出结论，而不是使用加权总分。
- [`12_kalshi_prediction_markets`](12_kalshi_prediction_markets.ipynb)：介绍首个由 CFTC 指定的预测市场：二元合约价格的含义以及数据源实际提供的价格；同一事件的一组阈值如何共同刻画一整个分布；以及构造特征前，需要了解报价背后有多少实际交易。
- [`13_polymarket_prediction_markets`](13_polymarket_prediction_markets.ipynb)：介绍其未受监管的对应市场。交易以 Polygon 区块链上的稳定币结算，且不向美国人士开放。本 Notebook 梳理两个平台上哪些差异会改变数据、但不改变交易方式，并发现其中一个平台的成交量字段实际上并非成交量。

<a id="45-using-text-data-for-nlp-features"></a>

### 4.5 使用文本数据构造 NLP 特征

本节提供一条把 SEC 申报文本转化为模型可用语料库的具体流水线，重点处理文档选择、章节抽取、清洗和时点正确的存储。这里有意停在特征化之前，使后续 NLP 章节继续构建前，工程基础已经清晰。只有抽取和存储层可审计且时间正确，文本特征才具备可信度。

- [`14_text_data_extraction`](14_text_data_extraction.ipynb)：可靠地从一份申报中提取指定章节：定位一个可能出现在目录、交叉引用和正文标题中的条目，核验抽取结果，并测量同一家公司连续两次申报之间的变化。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 04_fundamental_alternative_data/<notebook>.py

# 测试模式（Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "04_fundamental_alternative_data"
```

<a id="required-environment-variables"></a>

### 必需环境变量

第 4 章的部分 Notebook 会访问外部 API，因此需要凭证或身份标识请求头：

- `EDGAR_IDENTITY`：SEC EDGAR 要求使用 `"<Name> <email>"` 格式的 `User-Agent`，并会拒绝占位地址。此服务免费，无需账号或注册。启动 Jupyter 前，请在仓库根目录的 `.env` 文件中 `EDGAR_IDENTITY=` 一行填写你自己的姓名和电子邮件。

  本章的两个 Notebook 会实时访问 EDGAR，缺少该标识时将拒绝运行：`02_sec_filing_explorer` 和 `14_text_data_extraction`。`03_sec_form4_insider_transactions` 对应的 `form4_download.py` 脚本在下载时也需要它。本章其他内容通过 `data` 加载器读取仓库中已提交的快照，不会访问 SEC；包括已将申报文件下载到磁盘后的 `03`，以及 `04_sec_xbrl_fundamentals` 和 `10_institutional_holdings_13f`。
- `FRED_API_KEY`：仅实时下载 FRED 数据时需要。Notebook 执行时使用仓库内 Parquet 快照的 `06_fred_macro_eda` 和 `07_macro_data_alignment` 无需此密钥。

第 4 章的每个 Notebook 执行时间都远少于一分钟，峰值内存低于 3 GB；无需特别标注长时间运行或高内存需求。

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [历史时点数据与决策时点正确性](https://ml4trading.io/primer/point-in-time-data-and-decision-time-correctness/)

**进阶**

- [双时态数据模型与 as-of 查询](https://ml4trading.io/primer/bitemporal-data-models-and-as-of-queries/)
- [时点特征构造与数据版本](https://ml4trading.io/primer/point-in-time-feature-construction-and-data-vintages/)
- [具有时间有效性的证券主表与标识符历史](https://ml4trading.io/primer/time-valid-security-masters-and-identifier-histories/)
- [XBRL 基本面数据实践](https://ml4trading.io/primer/xbrl-fundamentals-in-practice/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Carol Alexander and Michael Dakos** (2019). [A Critical Investigation of Cryptocurrency Data and Analysis](https://doi.org/10.2139/ssrn.3382828).
- **Dirk G. Baur and Lee A. Smales** (2022). [Trading behavior in bitcoin futures: Following the “smart money”](https://doi.org/10.1002/fut.22332). *Journal of Futures Markets*.
- **Florian Berg et al.** (2022). [Aggregate Confusion: The Divergence of ESG Ratings*](https://doi.org/10.1093/rof/rfac033). *Review of Finance*.
- **Luyang Chen et al.** (2021). [Deep Learning in Asset Pricing](https://doi.org/10.48550/arXiv.1904.00745).
- **Si-An Chen et al.** (2023). [TSMixer: An All-MLP Architecture for Time Series Forecasting](https://arxiv.org/abs/2303.06053v5).
- **Feng Chi et al.** (2024). [The Use and Usefulness of Big Data in Finance: Evidence from Financial Analysts](https://doi.org/10.2139/ssrn.4035037).
- **Dean Croushore** (2008). [Frontiers of Real-Time Data Analysis](https://doi.org/10.2139/ssrn.1118356).
- **Kent Daniel and Sheridan Titman** (2006). [Market Reactions to Tangible and Intangible Information](https://doi.org/10.1111/j.1540-6261.2006.00884.x). *The Journal of Finance*.
- **Gene Ekster and Petter N. Kolm** (2020). [Alternative Data in Investment Management: Usage, Challenges and Valuation](https://doi.org/10.2139/ssrn.3715828).
- **T. Clifton Green and Shaojun Zhang** (2024). [Alternative Data in Active Asset Management](https://doi.org/10.3905/jpm.2024.1.638). *The Journal of Portfolio Management*.
- **Campbell R. Harvey et al.** (2022). [An Investor’s Guide to Crypto](https://doi.org/10.2139/ssrn.4124576).
- **Harrison Hong et al.** (2000). [Bad News Travels Slowly: Size, Analyst Coverage, and the Profitability of Momentum Strategies](https://doi.org/10.1111/0022-1082.00206). *The Journal of Finance*.
- **Jacques Joubert et al.** (2024). [Enhanced Backtesting for Practitioners](https://doi.org/10.3905/jpm.2024.1.637). *The Journal of Portfolio Management*.
- **Natthawut Kertkeidkachorn et al.** (2023). [FinKG: A Core Financial Knowledge Graph for Financial Analysis](https://doi.org/10.1109/ICSC56153.2023.00020).
- **Alfred Lehar and Christine A. Parlour** (2021). [Decentralized Exchange: The Uniswap Automated Market Maker](https://doi.org/10.2139/ssrn.3905316).
- **Yin Luo et al.** (2014). Seven Sins of Quantitative Investing.
- **R. David McLean and Jeffrey Pontiff** (2016). [Does Academic Research Destroy Stock Return Predictability?](https://doi.org/10.1111/jofi.12365). *Journal of Finance*.
- **Hunter Ng et al.** (2025). [Price Discovery and Trading in Prediction Markets](https://doi.org/10.2139/ssrn.5331995).
- **Tobias Preis et al.** (2013). [Quantifying Trading Behavior in Financial Markets Using Google Trends](https://doi.org/10.1038/srep01684). *Scientific Reports*.
- **Paul C. Tetlock** (2005). [Giving Content to Investor Sentiment: The Role of Media in the Stock Market](https://doi.org/10.2139/ssrn.685145).
- **Paul C. Tetlock** (2014). [Information Transmission in Finance](https://doi.org/10.1146/annurev-financial-110613-034449). *Annual Review of Financial Economics*.
