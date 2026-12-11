<a id="chapter-3-market-microstructure"></a>

# 第 3 章：市场微观结构

本章说明为什么不能把市场数据视为中性的价格序列。价差、深度、韧性、订单类型和日内交易状态会共同影响执行质量，也会改变成交与报价数据的含义。对于交易系统开发者，本章把“价格数据”还原为一个包含摩擦、激励和时序效应的经济对象。

<a id="learning-objectives"></a>

## 学习目标

* 解释流动性、订单类型、市场设计和日内交易状态如何影响观测到的市场数据与执行质量。
* 区分 L1、L2、L3、TAQ 和增强型 bar 数据集等主要市场数据产品，并根据研究或交易目标选择合适的数据。
* 解析基于消息的交易所数据，在执行核心生命周期和账务不变量的前提下，重建单一交易场所的限价订单簿。
* 解释主要订单簿指标和市场微观结构中的经验规律，同时认识单一交易场所可见数据的局限。
* 构建并比较时间驱动、活跃度驱动和信息驱动的 bar，包括何时需要成交方向分类和 Lee-Ready 对齐。
* 执行日内数据质量与交易时段划分检查，防止排序、时间戳和日历错误污染下游分析。

<a id="sections"></a>

## 章节结构

<a id="31-how-microstructure-impacts-price-formation"></a>

### 3.1 微观结构如何影响价格形成

本节说明为什么不能把市场数据视为中性的价格序列。价差、深度、韧性、订单类型和日内交易状态会共同影响执行质量，也会改变成交与报价数据的含义。对于交易系统开发者，本节把“价格数据”还原为一个包含摩擦、激励和时序效应的经济对象。

<a id="32-the-anatomy-of-modern-market-data-feeds"></a>

### 3.2 现代市场数据 Feed 的结构

本节梳理从最优买卖报价到完整订单级 feed 的市场数据层级，并说明数据选择本身就是策略选择。读者将了解 L1、L2、L3、TAQ、交易所专有 feed 和供应商增强型产品分别能揭示什么、不能揭示什么，以及时间戳语义、延迟和市场碎片化为什么会同时影响研究有效性与实盘可行性。

<a id="33-from-raw-messages-to-the-limit-order-book"></a>

### 3.3 从原始消息到限价订单簿

本节把原始交易所消息转化为一套具体的工程流程：解析、规范化、回放、验证，再分析单一交易场所的订单簿。该流程把消息流连接到订单簿状态，说明如何维护订单簿不变量，并厘清重建可见流动性的作用与局限。本节还把订单簿重建与具体的典型事实及研究产物联系起来，为本章提供实证基础。

- [`01_itch_parser`](01_itch_parser.ipynb)：演示如何解析 NASDAQ TotalView-ITCH 二进制协议。理解 MBO（message-by-order）数据，是构建微观结构 ML 特征的基础。（运行时间约 22 分钟；约需 8 GB RAM）
- [`02_itch_lob_reconstruction`](02_itch_lob_reconstruction.ipynb)：从 ITCH 消息重建限价订单簿（LOB），使用 `itch_messages` 数据。
- [`03_itch_lob_analysis`](03_itch_lob_analysis.ipynb)：分析重建后的订单簿数据，展示具有预测价值且有实证依据的规律。这些规律为第 7 章的特征工程和第 19 章的执行成本建模提供动机。（约需 13 GB RAM）
- [`04_itch_order_lifecycle_analysis`](04_itch_order_lifecycle_analysis.ipynb)：使用 NASDAQ ITCH 数据分析限价订单的完整生命周期，考察撤单率、时间动态以及高频做市在现代市场中的作用。使用 `message_type`、`nasdaq_itch` 数据。（约需 33 GB RAM）
- [`05_itch_trading_activity`](05_itch_trading_activity.ipynb)：使用 TotalView-ITCH 数据概览 NASDAQ 交易活动，检查消息构成和各证券的成交量集中度。（约需 31 GB RAM）
- [`06_itch_intraday_patterns`](06_itch_intraday_patterns.ipynb)：分析 NASDAQ ITCH 数据中的日内成交量模式，展示文献中充分记录的 U 形规律。波动率模式见 `07_itch_stylized_facts.py`，其中涵盖价差动态和买卖价反弹。
- [`07_itch_stylized_facts`](07_itch_stylized_facts.ipynb)：展示订单到达与撤销动态、买卖价反弹现象以及股票间流动性差异等基本微观结构规律。使用 `add_cancel_for_ticker` 数据。
- [`08_databento_lob_reconstruction`](08_databento_lob_reconstruction.ipynb)：三部分中的第 1 部分：LOB 重建 -> 订单流分析 -> Bar 校准。使用 `mbo_data` 数据。
- [`09_databento_mbo_analysis`](09_databento_mbo_analysis.ipynb)：三部分中的第 2 部分：LOB 重建 -> 订单流分析 -> Bar 校准。使用 `databento_day`、`mbo_data` 数据。
- [`10_iex_lob_reconstruction`](10_iex_lob_reconstruction.ipynb)：使用 IEX 免费历史市场数据演示 LOB 重建，为前面使用 NASDAQ ITCH 的 Notebook 提供读者可运行的替代方案。使用 `iex_hist` 数据。
- [`11_algoseek_taq_eda`](11_algoseek_taq_eda.ipynb)：2020 年 3 月 16 日，S&P 500 下跌 12%，创 1987 年以来最大单日跌幅。指数开盘下跌 7% 时，熔断机制暂停交易 15 分钟。（约需 22 GB RAM）
- [`12_algoseek_taq_lob_reconstruction`](12_algoseek_taq_lob_reconstruction.ipynb)：每笔交易都有买卖双方，但其中一方是主动方，因为它跨过价差要求立即成交。（约需 22 GB RAM）
- [`13_algoseek_minute_bars_eda`](13_algoseek_minute_bars_eda.ipynb)：系统检查 AlgoSeek TAQ 分钟 bar 数据集。与简单 OHLCV 不同，TAQ bar 含有 61 个预计算字段，用于描述每个交易分钟的报价动态、成交执行、主动方行为和流动性状况。

<a id="34-the-art-of-sampling-from-ticks-to-bars"></a>

### 3.4 采样方法：从 Tick 到 Bar

本节强调 bar 构建不是简单的记账工作，而是测量设计。内容比较 time、tick、volume、dollar 和 information-driven bar，解释成交分类与 Lee-Ready 方法，并为读者选择较简单的活跃时间 bar 或要求更高的 imbalance bar 提供依据。采样规则会改变训练数据的统计性质，因此与机器学习直接相关。

- [`14_itch_bar_sampling`](14_itch_bar_sampling.ipynb)：传统 OHLCV bar 按固定时间间隔采样数据，但市场产生信息的速度并不恒定。
- [`15_itch_lee_ready`](15_itch_lee_ready.ipynb)：使用 DataBento 的真实主动方标签验证 Lee-Ready 实现。使用 `databento_mbo`、`mbo_data` 数据。
- [`16_itch_information_bars`](16_itch_information_bars.ipynb)：该 Notebook 分为两个部分，使用 `mbo_data`、`trades` 数据。
- [`17_databento_bar_sampling`](17_databento_bar_sampling.ipynb)：三部分中的第 3 部分：LOB 重建 -> 订单流分析 -> Bar 校准。使用 `mbo_data`、`multiday_trades` 数据。

<a id="35-detecting-price-jumps-in-intraday-returns"></a>

### 3.5 识别日内收益跳跃

本节使用双幂变差和 Lee-Mykland（2008）检验，把日内收益分为连续成分和跳跃成分。剔除跳跃后，已实现方差、厚尾收益和标签分布的形态都会改变；由此得到的跳跃特征将用于第 7 章的标签条件设定和第 8 章的波动率状态特征。

- [`18_algoseek_jump_detection`](18_algoseek_jump_detection.ipynb)：在 AlgoSeek 分钟 bar 上，把日度已实现方差分解为连续成分（双幂变差）和跳跃成分；使用带多重检验校正临界值的 Lee-Mykland 非参数检验定位单个跳跃；再与简单的 |z|>4 规则比较。后者因为用单一日度波动率忽略日内时段形态，会漏掉多数跳跃。最终输出 symbol-day 粒度的跳跃特征面板。

<a id="36-microstructure-data-quality-and-sessionization"></a>

### 3.6 微观结构数据质量与交易时段划分

本节关注会在不易察觉的情况下污染研究的日内数据问题：排序错误、时间戳混淆、陈旧报价、无效订单簿状态转移、错误限定符和交易时段边界错误。这里把数据质量定义为可验证的不变量与可审计性，而不是一般的数据清洗，使读者形成面向微观结构研究的实务 QA 思路。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 03_market_microstructure/<notebook>.py

# Test mode (reduced data via Papermill)
uv run pytest tests/test_chapter_notebooks.py -v -k "03_market_microstructure"
```

<a id="memory-requirements"></a>

### 内存要求

ITCH 和 AlgoSeek-TAQ Notebook 会把跨多日、多标的的消息与 tick 分区载入内存。完整运行本章时，建议至少配备 32 GB 系统内存，64 GB 更理想。如果连续执行且不释放内存，下面五个高内存 Notebook 的累计需求会超过 100 GB。以下峰值常驻内存取自在 64 GB 工作站上的观测：

- `04_itch_order_lifecycle_analysis`：峰值约 33 GB
- `05_itch_trading_activity`：峰值约 31 GB
- `11_algoseek_taq_eda`：峰值约 22 GB
- `12_algoseek_taq_lob_reconstruction`：峰值约 22 GB
- `03_itch_lob_analysis`：峰值约 13 GB

其余编号 Notebook 在 8 GB 内存中可以正常运行。如果工作站内存少于 32 GB，请逐个运行高内存 Notebook，同时关闭其他高负载进程；每次运行后重启 kernel，让 Polars 释放线程本地内存池。

<a id="runtime-requirements"></a>

### 运行时间要求

多数 Notebook 可在一分钟内完成。唯一耗时较长的是原始 ITCH 解析：

- `01_itch_parser`：墙钟时间约 22 分钟，峰值 RSS 约 8 GB（单遍解析一个包含 4.23 亿条消息的交易日）

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**进阶**

- [限价订单簿机制与队列优先级](https://ml4trading.io/primer/limit-order-book-mechanics-and-queue-priority/)
- [微观结构噪声与买卖价反弹](https://ml4trading.io/primer/microstructure-noise-and-bid-ask-bounce/)
- [交易方向判定与 Lee–Ready 算法](https://ml4trading.io/primer/trade-signing-and-the-lee-ready-algorithm/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Albert S. Kyle** (1985). [Continuous Auctions and Insider Trading](https://doi.org/10.2307/1913210). *Econometrica*.
- **Ananth Madhavan** (2002). [Market Microstructure: A Practitioner's Guide](https://www.jstor.org/stable/4480415). *Financial Analysts Journal*.
- **Ananth Madhavan et al.** (1997). [Why Do Security Prices Change? A Transaction-Level Analysis of NYSE Stocks](https://www.jstor.org/stable/2962338). *The Review of Financial Studies*.
- **Andy Novocin and Bruce Weber** (2022). [Emerging Technologies and the Transformation of Exchange Trading Platforms](https://doi.org/10.3905/jpm.2022.1.390). *The Journal of Portfolio Management*.
- **Charles M. C. Lee and Mark J. Ready** (1991). [Inferring Trade Direction from Intraday Data](https://doi.org/10.1111/j.1540-6261.1991.tb02683.x). *The Journal of Finance*.
- **Craig W. Holden et al.** (2014). [The Empirical Analysis of Liquidity](https://doi.org/10.1561/0500000044). *Foundations and Trends® in Finance*.
- **Craig W. Holden et al.** (2023). [In the Blink of an Eye: Exchange-to-SIP Latency and Trade Classification Accuracy](https://doi.org/10.2139/ssrn.4441422).
- **David Easley et al.** (2012). [The Volume Clock: Insights into the High Frequency Paradigm](https://doi.org/10.2139/ssrn.2034858).
- **David Easley et al.** (2021). [Microstructure in the Machine Age](https://doi.org/10.1093/rfs/hhaa078). *The Review of Financial Studies*.
- **Joel Hasbrouck and Gideon Saar** (2013). [Low-Latency Trading](https://doi.org/10.2139/ssrn.1695460).
- **Lawrence R. Glosten and Paul R. Milgrom** (1985). [Bid, ask and transaction prices in a specialist market with heterogeneously informed traders](https://doi.org/10.1016/0304-405X(85)90044-3). *Journal of Financial Economics*.
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.
- **Martin D. Gould et al.** (2013). [Limit Order Books](http://arxiv.org/abs/1012.0349). *arXiv:1012.0349 [physics, q-fin]*.
- **Martin Reck** (2022). [Market Design—A Practitioner’s Perspective](https://doi.org/10.3905/jpm.2022.1.383). *The Journal of Portfolio Management*.
- **Matteo Aquilina et al.** (2021). [Quantifying the High-Frequency Trading “Arms Race”](https://doi.org/10.3386/w29011).
- **Maureen O'Hara** (2011). Market Microstructure Theory. *Wiley*.
- **Maureen O’Hara** (2015). [High frequency market microstructure](https://doi.org/10.1016/j.jfineco.2015.01.003). *Journal of Financial Economics*.
- **Nikolaus Hautsch and Ruihong Huang** (2012). [The market impact of a limit order](https://doi.org/10.1016/j.jedc.2011.09.012). *Journal of Economic Dynamics and Control*.
- **Ole E. Barndorff-Nielsen and Neil Shephard** (2004). [Econometric Analysis of Realized Covariation: High Frequency Based Covariance, Regression, and Correlation in Financial Economics](https://doi.org/10.1111/j.1468-0262.2004.00515.x). *Econometrica*.
- **Rama Cont et al.** (2014). [The Price Impact of Order Book Events](https://doi.org/10.1093/jjfinec/nbt003). *Journal of Financial Econometrics*.
- **Robert A. Schwartz et al.** (2022). [Equity Market Structure and the Persistence of Unsolved Problems: A Microstructure Perspective](https://doi.org/10.3905/jpm.2022.1.384). *The Journal of Portfolio Management*.
- **SEC** (2020). [Staff Report on Algorithmic Trading in U.S. Capital Markets](https://www.sec.gov/file/staff-report-algorithmic-trading-us-capital-markets).
- **Suzanne S. Lee and Per A. Mykland** (2008). [Jumps in Financial Markets: A New Nonparametric Test and Jump Dynamics](https://doi.org/10.1093/rfs/hhm056). *The Review of Financial Studies*.
- **Yichi Zhang et al.** (2025). [ClusterLOB: Enhancing Trading Strategies by Clustering Orders in Limit Order Books](https://doi.org/10.48550/arXiv.2504.20349).
- **Zihao Zhang et al.** (2019). [DeepLOB: Deep Convolutional Neural Networks for Limit Order Books](https://doi.org/10.1109/TSP.2019.2907260). *IEEE Transactions on Signal Processing*.
