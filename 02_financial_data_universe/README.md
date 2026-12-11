<a id="chapter-2-the-financial-data-universe"></a>

# 第 2 章：金融数据宇宙

本章为读者在接触任何数据集之前建立必要的概念图谱。重点不只是市场数据、基本面数据与另类数据的分类，而是每个数据集都内含关于时间戳、调整、标识符和修订的定义；这些选择决定数据在研究中究竟代表什么。

<a id="learning-objectives"></a>

## 学习目标

* 区分市场数据、基本面数据和另类数据，并解释数据集定义如何塑造每类数据在研究与交易应用中的含义。
* 比较主要资产类别的可观测性、市场惯例和工程约束，并识别市场结构如何改变可测量、可建模的对象。
* 运用金融数据质量框架诊断常见失效模式，尤其是时点违规、幸存者偏差、公司行动错误和标识符错配。
* 从数据质量、法律与合规、技术与商业维度开展供应商尽调。
* 选择适合研究和生产需求的存储与查询架构，包括何时使用分区文件、嵌入式分析数据库或服务端系统。

<a id="sections"></a>

## 章节结构

<a id="21-a-modern-taxonomy-of-financial-data"></a>

### 2.1 现代金融数据分类

本节为读者在接触任何数据集之前建立必要的概念图谱。重点不只是市场数据、基本面数据与另类数据的分类，而是每个数据集都内含关于时间戳、调整、标识符和修订的定义；这些选择决定数据在研究中究竟代表什么。

<a id="22-the-asset-class-market-data-landscape"></a>

### 2.2 各资产类别的市场数据图谱

本节从数据类别扩展到一项实务事实：对于股票、ETP、期货、期权、数字资产、外汇、固定收益、掉期和商品，“价格”“流动性”，甚至“数据集”本身都有不同含义。通过横向比较，读者可以理解为什么工程选择与市场结构不可分割。

- [`01_us_equities_eda`](01_us_equities_eda.ipynb)：介绍 Wiki Prices 数据集，这是一个不含幸存者偏差的美国股票价格集合。现实回测必须正确处理退市股票。
- [`02_corporate_actions`](02_corporate_actions.ipynb)：演示股票拆分和股息如何破坏历史价格序列，并说明主要数据供应商使用的行业标准后向复权方法。任何使用收益特征的 ML 模型都必须正确处理公司行动。
- [`03_etfs_eda`](03_etfs_eda.ipynb)：介绍贯穿全书 ETF 轮动动量案例研究的 50 只 ETF 标的池，并检查数据模式、覆盖范围、类别和数据质量。
- [`04_cme_futures_eda`](04_cme_futures_eda.ipynb)：介绍本书附带的 CME 期货数据集，说明数据结构、覆盖范围和期货数据的核心概念。
- [`05_futures_session_aggregation`](05_futures_session_aggregation.ipynb)：把按小时保存的连续期货数据（UTC）转换为按交易时段聚合的日频 bar。CME 期货交易日于美国中部时间下午 4:00 结束，日频 bar 必须遵守该边界，不能按 UTC 午夜切分。
- [`06_futures_continuous`](06_futures_continuous.ipynb)：从单个到期合约创建连续价格序列。Notebook 实现展期检测与 Panama、比率调整方法，在保留收益率特征的同时消除人为价格跳空。
- [`07_sp500_options_eda`](07_sp500_options_eda.ipynb)：检查 AlgoSeek S&P 500 Options Analytics 数据集。期权数据与现货市场数据本质不同，因为它包含关于预期波动率、方向性情绪和尾部风险的前瞻信息，这些信息无法直接从标的价格观察到。
- [`08_options_greeks_computation`](08_options_greeks_computation.ipynb)：从一阶原理推导并实现 Black-Scholes 期权定价框架，计算隐含波动率和全部 Greeks，并与 AlgoSeek 期权数据中的预计算值进行验证。
- [`09_options_continuous`](09_options_continuous.ipynb)：期权是会随时间衰减的工具。不同于股票或期货，期权价格同时反映标的敞口价值和剩余到期时间。
- [`10_crypto_perps_eda`](10_crypto_perps_eda.ipynb)：介绍 Binance Futures 加密资产数据集，检查小时级 OHLCV 数据与溢价指数（永续合约相对现货的价差）。这些数据支撑加密资产溢价套利案例研究。
- [`11_crypto_premium_analysis`](11_crypto_premium_analysis.ipynb)：演示如何使用 Binance 永续合约溢价指数数据，这是资金费率套利策略的基础。Notebook 加载、检查并分析主要加密资产的溢价动态，以识别潜在套利机会。
- [`12_fx_pairs_eda`](12_fx_pairs_eda.ipynb)：介绍来自 OANDA 的外汇数据集。外汇市场是无集中交易所的 OTC 市场，因此价格聚合自多个流动性提供方。

<a id="23-a-due-diligence-framework-for-data-sourcing"></a>

### 2.3 数据源尽调框架

这是本章风险控制的核心。许多表面上的研究成功其实由数据缺陷制造。本节围绕一般质量维度、金融特有失效模式、供应商评估和内部治理组织尽调，并把抽象警告转化为操作规则：时点正确性、幸存者处理、公司行动方法、标识符完整性、合法使用权和可复现的版本管理。

- [`13_data_quality_framework`](13_data_quality_framework.ipynb)：`ml4t-data` 提供金融数据质量检查工具。该 Notebook 使用 `us_equities` 数据演示完整工作流。
- [`14_point_in_time_validation`](14_point_in_time_validation.ipynb)：检查时点正确性。决策时使用当时尚不可得的信息会产生前视偏差，使回测表现虚高。
- [`15_survivorship_bias_detection`](15_survivorship_bias_detection.ipynb)：使用美国股票真实历史数据（US Equities，原 Quandl WIKI）检测并量化幸存者偏差。
- [`16_provider_comparison`](16_provider_comparison.ipynb)：ML4T 第三版，第 2 章：金融数据……

<a id="24-storing-data"></a>

### 2.4 数据存储

本节把数据纪律落实到基础设施决策。它不推崇单一技术栈，而是说明存储选择如何取决于访问模式、规模、并发和运维成熟度，并比较文件格式、嵌入式引擎与服务端数据库之间的取舍。读者既能得到适用于现代研究工作流的实用默认架构，也能判断何时有理由采用更复杂的系统。

- [`17_complete_pipeline`](17_complete_pipeline.ipynb)：演示端到端数据流水线，把本章概念串联起来；使用 `crypto_perps`、`wiki_provider` 数据。
- [`18_data_management`](18_data_management.ipynb)：说明如何使用 `ml4t-data` 管理规模化数据，使用 `universe` 数据。
- [`19_incremental_updates`](19_incremental_updates.ipynb)：在 DataManager 和 HiveStorage 基础上实现增量更新，使用 `all`、`treasury_yields` 数据。
- [`20_storage_benchmark_file`](20_storage_benchmark_file.ipynb)：比较 CSV、Parquet、Feather（Arrow IPC）与 HDF5 的写入、完整读取和列式访问，不引入查询引擎。
- [`21_storage_benchmark_database`](21_storage_benchmark_database.ipynb)：需要 Docker，并依赖 benchmark 环境和数据库服务。
- [`22_pandas_polars_benchmark`](22_pandas_polars_benchmark.ipynb)：在小、中、大三种规模的合成金融数据上，比较 pandas 与 Polars 的读取、筛选、分组、连接和惰性操作，为 §2.4 的内存引擎选择提供基准。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 02_financial_data_universe/<notebook>.py

# 测试模式（Papermill 会缩减数据量）
uv run pytest tests/test_chapter_notebooks.py -v -k "02_financial_data_universe"
```

<a id="nb21-storage_benchmark_database-prerequisites"></a>

### NB21 `storage_benchmark_database` 前置条件

`21_storage_benchmark_database` 会测试 7 个存储引擎（DuckDB、SQLite、TimescaleDB、ClickHouse、QuestDB、PostgreSQL、Polars Parquet）。其中 **DuckDB 和 SQLite 可以本地运行**，无需额外配置；另外五个需要先启动基准测试服务栈：

```bash
docker compose --profile benchmark up -d
```

如果没有这些服务，NB21 会静默退回到 2 个引擎子集（只包含 DuckDB + SQLite），§2.4 中的服务端数据库对比结果将无法复现。结束后使用 `docker compose --profile benchmark down` 关闭服务栈。

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [历史时点数据与决策时点正确性](https://ml4trading.io/primer/point-in-time-data-and-decision-time-correctness/)
- [简单收益与对数收益](https://ml4trading.io/primer/simple-returns-vs-log-returns/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Alex Lipton and Marcos Lopez de Prado** (2020). [Three Quant Lessons from COVID-19](https://doi.org/10.2139/ssrn.3580185).
- **B. Espen Eckbo and Markus Lithell** (2025). [Merger-Driven Listing Dynamics](https://doi.org/10.1017/S0022109023001394). *Journal of Financial and Quantitative Analysis*.
- **Charles M Jones** Understanding the Market for U.S. Equity Market Data.
- **David Easley et al.** (2021). [Microstructure in the Machine Age](https://doi.org/10.1093/rfs/hhaa078). *The Review of Financial Studies*.
- **David Vidal-Tomás** (2022). [Which cryptocurrency data sources should scholars use?](https://doi.org/10.1016/j.irfa.2022.102061). *International Review of Financial Analysis*.
- **Edwin J. Elton et al.** (1996). [Survivor Bias and Mutual Fund Performance](https://doi.org/10.1093/rfs/9.4.1097). *The Review of Financial Studies*.
- **Florian Berg et al.** (2022). [Aggregate Confusion: The Divergence of ESG Ratings*](https://doi.org/10.1093/rof/rfac033). *Review of Finance*.
- **Gene Ekster and Petter N. Kolm** (2020). [Alternative Data in Investment Management: Usage, Challenges and Valuation](https://doi.org/10.2139/ssrn.3715828).
- **Gueorgui S. Konstantinov** (2025). [On Systematic Currency Management](https://doi.org/10.3905/jpm.2025.1.724). *The Journal of Portfolio Management*.
- **Hunter Ng et al.** (2025). [Price Discovery and Trading in Prediction Markets](https://doi.org/10.2139/ssrn.5331995).
- **Igor Makarov and Antoinette Schoar** (2020). [Trading and arbitrage in cryptocurrency markets](https://doi.org/10.1016/j.jfineco.2019.07.001). *Journal of Financial Economics*.
- **Jacques Joubert et al.** (2024). [The Three Types of Backtests](https://doi.org/10.2139/ssrn.4897573).
- **John Lehoczky and Mark Schervish** (2018). [Overview and History of Statistics for Equity Markets](https://doi.org/10.1146/annurev-statistics-031017-100518). *Annual Review of Statistics and Its Application*.
- **Kingsley Y L Fong et al.** (2017). [What Are the Best Liquidity Proxies for Global Research?*](https://doi.org/10.1093/rof/rfx003). *Review of Finance*.
- **Lin William Cong et al.** (2023). [Crypto Wash Trading](https://doi.org/10.1287/mnsc.2021.02709). *Management Science*.
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.
- **Mark M. Carhart et al.** (2002). [Mutual Fund Survivorship](https://doi.org/10.1093/rfs/15.5.1439). *The Review of Financial Studies*.
- **Maureen O’Hara** (2015). [High frequency market microstructure](https://doi.org/10.1016/j.jfineco.2015.01.003). *Journal of Financial Economics*.
- **Nina Karnaukh et al.** (2015). [Understanding FX Liquidity](https://doi.org/10.2139/ssrn.2329738).
- **SEC** (2020). [Staff Report on Algorithmic Trading in U.S. Capital Markets](https://www.sec.gov/file/staff-report-algorithmic-trading-us-capital-markets).
- **Songrun He et al.** (2024). [Fundamentals of Perpetual Futures](https://doi.org/10.48550/arXiv.2212.06888).
- **Tim Loughran and Bill McDonald** (2020). [Textual Analysis in Finance](https://doi.org/10.1146/annurev-financial-012820-032249). *Annual Review of Financial Economics*.
- **Tyler Shumway** (1997). [The Delisting Bias in CRSP Data](https://doi.org/10.1111/j.1540-6261.1997.tb03818.x). *The Journal of Finance*.
- **William Beaver et al.** (2007). [Delisting returns and their effect on accounting-based market anomalies](https://doi.org/10.1016/j.jacceco.2006.12.002). *Journal of Accounting and Economics*.
- **Yin Luo et al.** (2014). Seven Sins of Quantitative Investing.
