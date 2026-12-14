<a id="machine-learning-for-trading-3rd-edition"></a>

# Machine Learning for Trading，第 3 版

> **非官方中文学习版。** 本仓库由 [dreaminate](https://github.com/dreaminate) 维护，把 Stefan Jansen 的 [machine-learning-for-trading](https://github.com/stefan-jansen/machine-learning-for-trading) 译成了中文。原作者没有参与，译文未经其审校。
>
> 汉化范围限于文字：README、文档、各章 README、Notebook 的说明单元，以及代码里的注释和文档字符串。代码逻辑与上游一致。个别 Notebook 的说明文字为了讲清楚而改写过，不全是逐句直译。上游更新后，本仓库随之合并并翻译新增内容，目前对应上游提交 [`0913839d`](https://github.com/stefan-jansen/machine-learning-for-trading/commit/0913839d559a3f497da8f9d204dc4f898986d192)（2026-12-10）。原仓库和书籍的版权归 Stefan Jansen 所有，见[许可证](#license)。

[![上游安装检查](https://github.com/stefan-jansen/machine-learning-for-trading/actions/workflows/reader-install.yml/badge.svg?branch=main)](https://github.com/stefan-jansen/machine-learning-for-trading/actions/workflows/reader-install.yml) [![Discord](https://img.shields.io/badge/Discord-join%20the%20readers-5865F2?logo=discord&logoColor=white)](https://discord.gg/Jdh9EANngc)

**从数据获取到实盘执行，构建、测试并部署由机器学习驱动的交易策略。**

[Stefan Jansen](https://www.linkedin.com/in/applied-ai/) 所著 [*Machine Learning for Trading, 3rd Edition*](https://amzn.to/4eigy2F) 的配套代码：27 章和九个案例研究，围绕一条端到端工作流从头重建，展示如何将研究想法变成能在真实市场中运行并持续运行的策略。

<p align="center">
  <a href="https://amzn.to/4eigy2F"><img src="assets/cover.png" width="45%" alt="Machine Learning for Trading，第 3 版"></a>
</p>

<p align="center">
  <a href="https://amzn.to/4eigy2F">获取图书</a> ·
  <a href="https://ml4trading.io?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_hero_home">ml4trading.io</a> ·
  <a href="#courses-and-workshops">课程与免费直播</a> ·
  <a href="https://ml4trading.io/primer/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_hero_primer">112 篇背景导读</a> ·
  <a href="https://discord.gg/Jdh9EANngc">Discord</a>
</p>

**在找第二版？** 完整、稳定的第二版保存在原作者仓库的 `second-edition` 分支：在原作者仓库中执行 `git checkout second-edition`，所有内容的位置都与该版书中的说明一致。

**可按学习目标选择版本，也可以搭配使用。** 第二版逐章教授机器学习算法，有些从零实现。在 [`13_unsupervised_learning/03_clustering_algorithms/`](https://github.com/stefan-jansen/machine-learning-for-trading/tree/second-edition/13_unsupervised_learning/03_clustering_algorithms) 中，`06_gaussian_mixture_models.ipynb` 先演示 EM 算法再拟合混合模型，`02_kmeans_implementation.ipynb` 手工实现 k-means。第三版围绕将模型变为可持续运行策略的流程，配置方法并解释配置原因。线性模型、树、梯度提升、聚类、降维和基础网络等两版共有内容，可在第二版学习算法；第三版新增的方法见本版。[背景导读](https://ml4trading.io/primer/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_reading_path) 按概念补充相关统计知识。

<a id="contents"></a>

## 目录

- [第三版的新内容](#whats-new-in-the-third-edition)
- [九个案例研究](#nine-case-studies)，本版的结构核心
- [课程与工作坊](#courses-and-workshops)
- [各章代码](#the-code-chapter-by-chapter)，27 份章节指南
- [快速开始](#quick-start)：安装、下载数据、运行第一个 Notebook
- [配套资源](#companion-resources)：概念入门文章、agent skills 和六个程序库
- [仓库布局](#repository-layout)
- [读者社区](#community)，Discord 交流

---

<a id="whats-new-in-the-third-edition"></a>

## 第三版的新内容

全书沿一条路径展开：从数据基础设施和策略研究出发，跨过区分调参与评估的*证据边界*，进入部署和监控；当策略优势衰减时，通过反馈循环重新训练、暂停或停用策略。

<p align="center">
  <img src="assets/workflow.png" width="90%" alt="ML4T 工作流：数据基础设施、策略研究、区分调参与评估的证据边界、部署，以及重训/暂停/退役反馈闭环">
</p>

前两版按技术主题逐一推进，第三版则完整贯通这一流程，并加入了大量新内容：

- **更丰富的模型工具箱**：从梯度提升（XGBoost、LightGBM、CatBoost）到深度时间序列架构（PatchTST、iTransformer、TSMixer、TCN、Mamba），再到较新的表格模型和潜在因子模型（TabPFN、TabM、条件自编码器和监督自编码器）。
- **专门的策略设计章节**：交易成本与风险管理现在各占一整章，这是前版所没有的。它们与组合构建、策略综合相衔接，将原始信号转换为确定了头寸规模、考虑了成本与风险的投资组合。
- **完整的生产运行部分**：实盘交易系统（Interactive Brokers、Alpaca、QuantConnect）、MLOps 与治理（漂移检测、安全发布、熔断器、特征库、实验跟踪），以及*运行*策略时面对的实际运维问题，而不止于构建策略。
- **生成式 AI**：以 SEC 文件为依据的检索增强生成、知识图谱与 Graph RAG，以及自主多智能体研究系统。
- **因果机器学习**：通过 Double ML、贝叶斯结构时间序列和因果发现，区分真实效应与伪相关。
- **强化学习**：最优执行、考虑库存的做市，以及深度对冲。
- **合成金融数据**：在历史数据较短时，使用 TimeGAN、Tail-GAN、Sig-CWGAN 和基于扩散模型的生成器进行验证。

方法论的严谨性是本书的核心主题，而非事后的补充。全书在探索与确认之间划出明确的*证据边界*，贯穿使用 walk-forward 交叉验证，并正面处理让大多数回测在不知不觉中失效的多重检验与过拟合问题。相关工具包括 Deflated Sharpe Ratio、Rademacher Anti-Serum 和 White's Reality Check，并通过 conformal prediction 如实估计不确定性。

数据层转向 **Polars**，以实现快速、基于表达式的数据操作；每章均配备**可复现的 Docker 环境**，使结果可在不同机器上复现。建模和可视化栈还包括 PyTorch、LightGBM、Optuna 和 Plotly。

<a id="nine-case-studies"></a>

### 九个案例研究

第三版的结构核心是贯穿全书的**[九个案例研究](case_studies/)**。ETF、加密资产永续合约、日内股票、期权、外汇、期货和股票因子面板均经过*同一条*流水线：从原始数据和标签，到特征、模型、回测、成本、附加风险控制，最后进行部署评估。将一套严格流程用于九类差异很大的市场，可以看清它何时有效、何时失效，以及原因。

| 案例研究                                                              | 资产类别        | 频率 | 研究内容                                                             |
|-------------------------------------------------------------------------|--------------------|-----------|------------------------------------------------------------------------------|
| [ETFs](case_studies/etfs/)                                              | 多资产 ETF   | 日频     | 100 只 ETF 的跨资产动量与均值回复                      |
| [Crypto Perps](case_studies/crypto_perps_funding/)                      | 加密资产             | 每 8 小时  | 永续合约资金费率套利                                  |
| [NASDAQ-100](case_studies/nasdaq100_microstructure/)                    | 股票           | 15 分钟    | 基于订单流和限价订单簿的日内微观结构信号                  |
| [S&P 500 Equity + Options](case_studies/sp500_equity_option_analytics/) | 股票 + 期权 | 日频     | 利用隐含波动率特征增强选股                   |
| [US Firm Characteristics](case_studies/us_firm_characteristics/)        | 股票           | 月频   | 公司层面的特征面板（规模、价值、动量、质量）            |
| [FX Pairs](case_studies/fx_pairs/)                                      | 外汇                 | 日频     | 主要货币对的 carry 与动量                               |
| [CME Futures](case_studies/cme_futures/)                                | 期货            | 日频     | 商品和金融期货的期限结构与展期收益信号 |
| [S&P 500 Options](case_studies/sp500_options/)                          | 期权            | 日频     | 纯期权策略（跨式组合、delta 对冲头寸）                  |
| [US Equities](case_studies/us_equities_panel/)                          | 股票           | 日频     | 美国股票大横截面及经典因子暴露               |

---

<a id="courses-and-workshops"></a>

## 课程与工作坊

直播班课、单日工作坊和免费课程均在 [Maven](https://maven.com/stefan-jansen?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_stefan_jansen) 排期。下列清单每天根据该排期生成。

<!-- offerings:all start -->
### Machine Learning for Trading

从头到尾讲解本仓库实现的工作流。

| 时间 | 课程 | 学习收获 |
|------|----------|---------------------|
| 自定进度 | [Foundations](https://maven.com/stefan-jansen/ml4t-foundations?utm_source=github&utm_medium=readme&utm_campaign=foundations_self_paced&utm_content=readme_offering_ml4t_foundations) | 亲自搭建完整的 ML for Trading 流水线，并形成证据，说明它能证明什么、不能证明什么。 |
| 2026 年 12 月 12 日 | [ML for Trading in the Age of AI Agents](https://maven.com/stefan-jansen/ml4t-ai-agents?promoCode=ML4T-WS-50&utm_source=github&utm_medium=readme&utm_campaign=trading_workshop_20261212&utm_content=readme_offering_ml4t_ai_agents) | 完整实践一项 ETF 策略，从构想到贴近现实的交易仿真。 |
| 2027 年 2 月 11 日至 4 月 29 日 | [Research to Production](https://maven.com/stefan-jansen/research-to-production?utm_source=github&utm_medium=readme&utm_campaign=r2p_20270211&utm_content=readme_offering_research_to_production) | 将一个研究想法从问题推进为已核算成本、可监控的策略，并保留让结果可以核查的证据记录。 |

**免费直播课程**，录像将发送给所有报名者：[《机器学习与交易》第 3 版：从数据到 AI 智能体](https://maven.com/p/71e502?utm_source=github&utm_medium=readme&utm_campaign=lesson_71e502&utm_content=readme_lesson_71e502)（12 月 23 日周三，11:00 ET / 16:00 UTC） · [用 AI 智能体构建机器学习交易策略](https://maven.com/p/f4e7f5?utm_source=github&utm_medium=readme&utm_campaign=lesson_f4e7f5&utm_content=readme_lesson_f4e7f5)（1 月 21 日周四，11:00 ET / 16:00 UTC）

**近期课程录像**，注册后免费获取：[机器学习交易研究的开源工具](https://maven.com/p/bb56cd?utm_source=github&utm_medium=readme&utm_campaign=trading_ll_20261125&utm_content=readme_recording_bb56cd)（11 月 25 日） · [用 AI 智能体构建机器学习交易研究工作流](https://maven.com/p/b7d06f?utm_source=github&utm_medium=readme&utm_campaign=trading_ll_20261118&utm_content=readme_recording_b7d06f)（11 月 18 日）

<a id="agentic-systems"></a>

### 智能体系统

设计推理过程可以审计的多智能体系统。

| 时间 | 课程 | 学习收获 |
|------|----------|---------------------|
| 2027 年 2 月 6 日 | [Agent Engineering: Build, Evaluate, and Deploy AI Agents](https://maven.com/stefan-jansen/agent-engineering?utm_source=github&utm_medium=readme&utm_campaign=agent_workshop_20270206&utm_content=readme_offering_agent_engineering) | 从智能体基础知识出发，构建可运行的多智能体系统，并通过评估框架判断系统是否有效。 |

**免费直播课程**，录像将发送给所有报名者：[如何用 ReAct、反思和规划构建 AI 智能体](https://maven.com/p/c08373?utm_source=github&utm_medium=readme&utm_campaign=lesson_c08373&utm_content=readme_lesson_c08373)（1 月 7 日周四，11:00 ET / 16:00 UTC）

**近期课程录像**，注册后免费获取：[如何评估 AI 智能体：从执行轨迹到发布决策](https://maven.com/p/1829d6?utm_source=github&utm_medium=readme&utm_campaign=lesson_1829d6&utm_content=readme_recording_1829d6)（12 月 10 日）

*班课之间，[**Insights** 通讯](https://insights.ml4trading.io/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home)每周围绕相同主题，逐一介绍相关来源。*
<!-- offerings:all end -->

---

<a id="the-code-chapter-by-chapter"></a>

## 各章代码

每章对应一个目录，开头的指南会将书中各节对应到实现它们的 Notebook，并列出各自所需的数据。书中不列出代码，因此这些指南提供了各章的实现入口：读完一章，再打开它的目录。导论和结尾章节之间，是按工作流组织的六个部分。

<a id="introduction"></a>

### 导论

| 章节 | 内容 |
|---------|----------------|
| **[1. 流程就是你的优势](01_process_is_edge/)** | 为什么流程纪律比模型复杂程度更重要：作为研究到生产系统的 ML4T 工作流、基于因子收益与宏观指标的市场状态识别，以及区分探索与确认的证据边界。 |

<a id="part-i---financial-data-chapters-2-5"></a>

### 第一部分 - 金融数据（第 2-5 章）

后续章节所依赖的市场、金融工具和基础设施：数据源分类，将交易所原始消息转换为可用于特征计算的 bars，符合时点可得性的基本面数据，以及用于稳健验证的合成历史数据。

| 章节 | 内容 |
|---------|----------------|
| **[2. 金融数据全景](02_financial_data_universe/)** | 综述八类资产，量化幸存者偏差，对存储格式（Parquet、DuckDB、kdb+、TimescaleDB）进行基准测试，并介绍贯穿全书的数据质量框架。 |
| **[3. 市场微观结构](03_market_microstructure/)** | 解析 NASDAQ ITCH，从多个来源重建限价订单簿，验证 Lee-Ready 交易方向分类，并比较 bar 采样方法；其中 dollar bars 的收益分布最接近正态。 |
| **[4. 基本面与另类数据](04_fundamental_alternative_data/)** | 符合时点可得性的 SEC EDGAR 流水线、跨标识符系统的实体解析、宏观与商品基本面，以及另类数据评估，包括加密资产链上数据和预测市场（Kalshi、Polymarket）。 |
| **[5. 合成金融数据](05_synthetic_data/)** | 使用保真度、实用性和隐私框架，分别评估 TimeGAN、Tail-GAN、Sig-CWGAN、Diffusion-TS 和基于 LLM 的表格数据生成。 |

<a id="part-ii---research-design-and-feature-engineering-chapters-6-10"></a>

### 第二部分 - 研究设计与特征工程（第 6-10 章）

先定义交易问题，再将数据转换为可供模型使用的信号：研究设计、标签、特征，以及用于确定模型能学到什么的评估。

| 章节 | 内容 |
|---------|----------------|
| **[6. 策略研究框架](06_strategy_definition/)** | 资产池规则、决策时间安排、成本模型、评估协议和运行记录。介绍九个案例研究，以及贯穿第 7-20 章的 walk-forward 交叉验证规范。 |
| **[7. 定义学习任务](07_defining_the_learning_task/)** | 未来收益、triple-barrier 和 trend-scanning 标签；信息系数、分位数分析与可行性筛选；利用 BH-FDR 和 Deflated Sharpe Ratio 控制多重检验；因果合理性检查。 |
| **[8. 金融特征工程](08_financial_features/)** | 源自价格的五类特征（动量、反转、波动率、流动性、微观结构）、结构性与跨金融工具特征、宏观和日历背景，以及结合稳健性检验的特征选择。 |
| **[9. 基于模型的特征提取](09_model_based_features/)** | 从拟合模型中提取特征：平稳性诊断、Kalman 滤波器、Fourier 与小波频谱特征、GARCH 波动率及 HMM 状态概率，全部遵守时点可得性要求。 |
| **[10. 文本特征工程](10_text_feature_engineering/)** | 从词袋到 Transformer：TF-IDF、Word2Vec 和 GloVe 嵌入、LSTM 序列模型、FinBERT 情感分析、金融 NER 微调，以及新闻收益信号构建。 |

<a id="part-iii---model-development-chapters-11-15"></a>

### 第三部分 - 模型开发（第 11-15 章）

五个模型家族应用于同一组九个案例研究，每个模型都建立在线性基线之上。

| 章节 | 内容 |
|---------|----------------|
| **[11. 机器学习流水线](11_ml_pipeline/)** | 以后续每个模型都须超越的 Ridge、LASSO 和 Elastic Net 为基线，通过逻辑回归预测方向、SHAP 解释模型、conformal prediction 估计不确定性，并对九个案例研究进行比较。 |
| **[12. 梯度提升与高级表格模型](12_gradient_boosting/)** | 使用 Optuna 对 XGBoost、LightGBM 和 CatBoost 进行多目标调参，并考察深度表格模型 TabPFN 和 TabM；介绍 TreeSHAP 可解释性。梯度提升在大多数案例研究中是表现最强的表格模型。 |
| **[13. 时间序列深度学习](13_dl_time_series/)** | 将 LSTM、N-BEATS、PatchTST、iTransformer、TFT、TSMixer、TCN 和 Mamba 放在 LTSF-Linear 争论的背景下考察，给出选择框架和跨数据集证据，说明深度模型何时有帮助。 |
| **[14. 潜在因子模型](14_latent_factors/)** | PCA 特征投资组合、具有时变载荷的 IPCA、条件与监督自编码器、对抗式 SDF 估计，以及收益率曲线分解。 |
| **[15. 因果机器学习](15_causal_estimation/)** | 利用 Double Machine Learning 分离因子的处理效应，利用贝叶斯结构时间序列评估事件影响，并通过 PCMCI、NOTEARS 和 VAR-LiNGAM 进行因果发现。 |

<a id="part-iv---strategy-implementation-chapters-16-20"></a>

### 第四部分 - 策略实现（第 16-20 章）

从预测到可部署的策略：回测、组合构建、成本、风险与综合。

| 章节 | 内容 |
|---------|----------------|
| **[16. 策略仿真](16_strategy_simulation/)** | 将回测视为证伪：制定交易协议、比较向量化与事件驱动引擎、建立 ETF 基线、进行市场状态诊断，并用 Deflated Sharpe Ratio、Rademacher Anti-Serum 和 White's Reality Check 控制过拟合。 |
| **[17. 投资组合构建](17_portfolio_construction/)** | 从评分到组合：均值-方差优化及其缺陷、Hierarchical Risk Parity、Kelly criterion、conformal position sizing、深度配置，以及受控的配置器比较。 |
| **[18. 交易成本](18_transaction_costs/)** | 成本分类、价差估计、市场冲击校准、执行算法（VWAP、TWAP、Almgren-Chriss）、交易成本分析，以及不同资产类别之间差异很大的盈亏平衡成本。 |
| **[19. 风险管理](19_risk_management/)** | VaR 与 CVaR 尾部度量、回撤与路径风险控制、因子和行业分解、压力测试、自适应附加风险控制、深度对冲和紧急停止机制；附加风险控制的效果取决于具体策略。 |
| **[20. 策略综合](20_strategy_synthesis/)** | 九个实验揭示如何将预测转换为策略：IC-Sharpe 去相关、Fundamental Law 诊断、模型家族级联、成本下的存续分析，以及留出集上的失效模式。 |

<a id="part-v---advanced-ai-chapters-21-24"></a>

### 第五部分 - 高级 AI（第 21-24 章）

面向金融的强化学习、大语言模型、知识图谱和自主智能体。

| 章节 | 内容 |
|---------|----------------|
| **[21. 用于执行与对冲的强化学习](21_rl_execution_hedging/)** | 金融问题的 MDP 建模、DQN、PPO 与 SAC、最优执行、结合库存管理的做市、使用 PFHedge 进行深度对冲、用于还原策略的逆强化学习，以及仿真与现实之间的差距。 |
| **[22. 面向金融研究的 RAG](22_rag_financial_research/)** | 以 SEC 文件为依据的检索增强生成：数据摄取、领域专用嵌入、结合重排序的混合检索、基于约束的提示、评估与失效诊断，以及向智能体工作流的过渡。 |
| **[23. 知识图谱](23_knowledge_graphs/)** | 知识图谱何时值得付出基础设施成本：从 SEC 文件构建图谱、用于多跳推理的 Graph RAG、用作机器学习特征的 GNN 嵌入与中心性、金融网络，以及时间泄漏防控。 |
| **[24. 自主智能体](24_autonomous_agents/)** | ReAct、Tree of Thoughts 和 Reflexion 架构、记忆系统、工具契约、工程栈（LangGraph、Claude SDK）、有状态的股票研究智能体、通过对抗辩论进行的多智能体预测，以及生产运行可靠性。 |

<a id="part-vi---production-chapters-25-26"></a>

### 第六部分 - 生产运行（第 25-26 章）

将策略投入实盘：交易系统，以及使策略持续运行的运维基础设施。

| 章节 | 内容 |
|---------|----------------|
| **[25. 实盘交易系统](25_live_trading/)** | 连接研究与生产的框架：Interactive Brokers 和 Alpaca 集成、托管平台（QuantConnect）、订单生命周期管理、流水线验证，以及运行准备情况。 |
| **[26. MLOps 与治理](26_mlops_governance/)** | 区分流水线偏离与性能衰减的失效分类、漂移检测、安全模型发布、熔断器、特征库和实验跟踪。 |

<a id="conclusion"></a>

### 结语

| 章节 | 内容 |
|---------|----------------|
| **[27. 系统化优势](27_systematic_edge/)** | 系统化投资理念、量化职业路径、学习资源、研究前沿，以及如何建立自己的优势。本章与第 1 章首尾呼应：流程就是优势。 |

---

<a id="quick-start"></a>

## 快速开始

**首次使用？请依次阅读以下三篇。**

1. **[这个仓库是什么，又不是什么](docs/what-this-is.md)** - 哪些内容可以用一条命令复现，修改配置可以实现什么，哪些内容需要实际算力或授权数据，以及本仓库不作哪些承诺。安装任何东西之前，花五分钟读完。
2. **[安装](docs/installation.md)** - 完整介绍 Linux、Windows WSL2、macOS、Docker 和 GPU 环境。
3. **[运行 Notebook](docs/running-notebooks.md)** - 案例研究流水线、运行日志，以及如何在不影响已下载结果的情况下进行实验。

以下命令都应在你自己电脑的终端中输入，而非在 GitHub 网页中输入，并**从仓库根目录**运行。如果还不熟悉命令行，请先阅读**[开始之前](docs/installation.md#before-you-begin)**。

<a id="1-clone-and-install"></a>

### 1. 克隆与安装

```bash
git clone https://github.com/dreaminate/machine-learning-for-trading-zh.git machine-learning-for-trading
cd machine-learning-for-trading
cp .env.example .env   # 默认值可以直接使用；开始时不需要修改其中的内容
```

然后选择一种环境。**方案 A：Docker**，包含全部依赖，不需要编译器：

```bash
docker compose pull ml4t
```

**方案 B：本地 `uv` 环境**，适用于 macOS、Linux 或 WSL2 内部。使用 `uv` 自己的安装程序，不要使用 `pip`；多数当前系统未安装它，或它会拒绝安装：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env   # 安装程序给出的命令；立即将 uv 加入当前终端的 PATH
uv sync
```

方案 B 会从源码编译若干依赖，包括 `scikit-learn`，因此需要 C/C++ 编译器和 Python 头文件：Ubuntu、Debian 和 WSL2 使用 `sudo apt install build-essential python3-dev`，macOS 使用 `xcode-select --install`。请预留约 **16 GB** 磁盘空间（环境 11 GB、免费数据集 4 GB、Git 历史 0.9 GB）。

| 平台 | 选择 | 原因 |
|----------|------|-----|
| Linux | 两者均可 | 每次发布都会验证两条路径 |
| macOS，Apple Silicon | **B** | 每次发布前均在真实硬件上走通。只有使用那十二个已预先执行、但没有 arm64 构建的 `ml4t-py312` Notebook，以及第 2 章的容器化数据库基准测试时，Docker 所占的磁盘空间才有必要 |
| macOS，Intel | **A** | PyTorch 不发布 macOS x86_64 wheel，因此本地方案无法完成依赖解析 |
| Windows | 两者均可，但必须**在 WSL2 内部** | 在管理员 PowerShell 中运行 `wsl --install -d Ubuntu`，重启后再运行一次：首次运行通常只安装 WSL 运行时，而没有安装发行版。然后在 Ubuntu 终端中按 Linux 说明操作。不支持安装到 Windows Python 中，这样安装无法运行 |

<a id="2-download-data"></a>

### 2. 下载数据

多数 Notebook 需要数据集。先下载无需 API 密钥的免费数据集：

```bash
uv run python data/download_all.py --free-only
```

这会下载七个数据集，约 **4 GB**，耗时约十二分钟，其中几乎全部体积来自第 4 章才首次用到的公司特征面板。如果希望先下载约 75 MB，等章节需要时再获取该面板：

```bash
uv run python data/download_all.py --free-only --skip-firm-characteristics
```

Docker 方案不使用宿主机 Python：请在 Jupyter Lab 终端（**File → New → Terminal**）中运行同一命令，但去掉 `uv run`。**[数据指南](data/README.md)**记录了每个数据集、API 密钥设置、加载器和存储层级。

**可选：预计算结果。** 如果希望在不重新训练的情况下探索已发布的第 11-20 章九个案例研究，可以下载它们经过验证的注册表、预测、模型文件和回测产物：

```bash
uv run python scripts/download_artifacts.py
```

<a id="3-run-notebooks"></a>

### 3. 运行 Notebook

先用安装验证命令确认环境。它会为每个组件打印一行 PASS 或 FAIL；任何必需组件验证失败时，命令都会以非零状态退出：

```bash
uv run python scripts/verify_installation.py                     # 方案 B
docker compose run --rm ml4t python scripts/verify_installation.py   # 方案 A
```

Notebook 采用 [Jupytext](https://jupytext.readthedocs.io/) 配对文件形式：一份 `.py` 源码和一份生成的 `.ipynb`。`uv sync` 已安装 Jupyter Lab。请从仓库根目录启动，选择以下**一条**路径：

```bash
# 方案 B，本地 uv。完整打开它打印的带令牌 URL。
ML4T_DATA_PATH="${ML4T_DATA_PATH:-$PWD/data}" uv run jupyter lab

# 方案 A，Docker。随后在浏览器中打开 http://localhost:8888，无需令牌。
docker compose up ml4t
```

本地启动命令中的 `ML4T_DATA_PATH` 前缀为加载器提供绝对路径，因为 Jupyter 会以各 Notebook 所在的章节文件夹作为工作目录；如果不设置，加载器就会在该文件夹中搜索，并报告数据集缺失。它会保留你已导出的变量值，未设置时默认使用本仓库的 `data/`。Docker 方案不需要此前缀：compose 文件会在容器内设置该变量。有关第一个 Notebook 的操作步骤、案例研究流水线、Papermill 参数和实验工作流，请参阅**[运行 Notebook](docs/running-notebooks.md)**。

<a id="docker-images"></a>

### Docker 镜像

多数 notebook 使用默认 **ml4t** 镜像；少数需要专门镜像，这些 notebook 会在开头说明。完整信息见 **[Docker 环境指南](envs/README.md)**。

| 镜像        | 覆盖范围                                                           | 使用场景        |
|--------------|------------------------------------------------------------------|-------------------------|
| `ml4t`       | 全部 27 章 + 9 个案例研究（CPU）                           | 所有内容的默认选择  |
| `ml4t-gpu`   | 相同的 `ml4t` 镜像，使用 NVIDIA 运行时运行（`--profile gpu`） | 深度学习章节  |
| `ml4t-py312` | 用于 signatory、esig、gensim、tfcausalimpact 的 Python 3.12           | 约 10 个 Notebook           |
| `benchmark`  | 数据库客户端（TimescaleDB、ClickHouse、QuestDB、InfluxDB）    | 第 2 章存储基准测试 |
| `rapids`     | RAPIDS cuML + LightGBM CUDA（本地构建）                      | 第 12 章的一个 GPU 基准测试  |

---

<a id="companion-resources"></a>

## 配套资源

各章所依赖、但未在章内重复刊载的三类资源，均位于[配套网站](https://ml4trading.io?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home)。

- **[112 篇概念入门文章](https://ml4trading.io/primer/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_primer)**是免费开放的讲解，每个概念一页，覆盖各章默认读者已经掌握的知识：限价订单簿机制、双时态数据模型、分数阶差分、因子研究中的多重检验、conformal prediction、Deflated Sharpe Ratio、Hierarchical Risk Parity、Almgren-Chriss 执行和 walk-forward 验证。阅读全文需要免费账户，无需安装。
- **[61 个 agent skills](https://ml4trading.io/skills/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_skills)**是供编码智能体使用的任务操作方案，每个方案都包含与人工完成该任务时相同的前视偏差、数据泄漏和多重检验防护。它们覆盖研究循环：构建 bars 和 triple-barrier 标签、特征选择、purged walk-forward CV、成本模型与 tear sheets、头寸规模确定、紧急停止机制和实盘监控。目录可免费浏览；打开某个 skill 的详情需要网站账号。这些技能以 Markdown 编写，采用 Apache-2.0 许可，可从 [ml4t/skills](https://github.com/ml4t/skills) 获取，并使用 `scripts/install.sh` 平铺安装到智能体读取的目录。
- **[六个 Python 库](https://ml4trading.io/libraries/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_libraries)**承载 Notebook 所依赖的流水线，分别对应工作流的一个阶段。每个库都是可用于生产的程序包，附有文档，也可独立使用：

| 程序库                                                     | 阶段      | 功能                                                                   | 源码 |
|-------------------------------------------------------------|------------|--------------------------------------------------------------------------------|---|
| [`ml4t-data`](https://ml4trading.io/docs/data/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_docs_data)             | 数据       | 通过统一接口从 19+ 家提供方获取市场数据        | [`ml4t/data`](https://github.com/ml4t/data) |
| [`ml4t-engineer`](https://ml4trading.io/docs/engineer/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_docs_engineer)     | 信号     | 特征、标签、alternative bars，以及防泄漏的数据集准备       | [`ml4t/engineer`](https://github.com/ml4t/engineer) |
| [`ml4t-models`](https://ml4trading.io/docs/models/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_docs_models)         | 模型     | 面向金融的潜在因子、SDF、直接预测与组合学习 | [`ml4t/models`](https://github.com/ml4t/models) |
| [`ml4t-diagnostic`](https://ml4trading.io/docs/diagnostic/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_docs_diagnostic) | 评估 | 特征验证、策略诊断与 Deflated Sharpe Ratio        | [`ml4t/diagnostic`](https://github.com/ml4t/diagnostic) |
| [`ml4t-backtest`](https://ml4trading.io/docs/backtest/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_docs_backtest)     | 策略   | 具有真实执行机制的事件驱动回测                              | [`ml4t/backtest`](https://github.com/ml4t/backtest) |
| [`ml4t-live`](https://ml4trading.io/docs/live/?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_docs_live)             | 部署 | 集成券商接口的生产交易系统                                    | [`ml4t/live`](https://github.com/ml4t/live) |

---

<a id="repository-layout"></a>

## 仓库布局

```text
machine-learning-for-trading/
├── 01_process_is_edge/ … 27_systematic_edge/   27 章，Jupytext .py + .ipynb，每章均有 README
├── case_studies/     九个数据集贯穿完整流水线（第 6 章 → 第 20 章）
├── data/             各数据集的下载脚本与加载器      → data/README.md
├── utils/            共享的配置、路径、样式、建模与 CV 代码 → utils/README.md
├── scripts/          读者工具（安装检查、Notebook 同步、产物） → scripts/README.md
├── tests/            Papermill Notebook 执行与单元检查，在 CI 中运行 → tests/README.md
├── envs/             各镜像的 Dockerfile                          → envs/README.md
├── docs/             仓库介绍、安装和 Notebook 执行指南
├── docker-compose.yml    全部 Docker 服务
├── pyproject.toml · uv.lock    固定版本的依赖（uv）
└── matplotlibrc      图表样式，从仓库根目录自动应用
```

---

<a id="community"></a>

## 读者社区

ML4T Discord 供读者共同学习，讨论章节、案例、数据和安装问题，以及使用六个程序库构建的项目。直播课程学生在同一服务器内拥有班级频道。

[加入 Discord](https://discord.gg/Jdh9EANngc)。

---

<a id="contributing-and-feedback"></a>

## 贡献与反馈

欢迎报告错误、失效链接或建议。读者的提问与更正帮助这份代码持续更新。

- **译文问题**（错译、漏译、中文表述）：[在本仓库提交 issue](https://github.com/dreaminate/machine-learning-for-trading-zh/issues)
- **代码问题**（报错、计算结果、数据路径）：[在原仓库提交 issue](https://github.com/stefan-jansen/machine-learning-for-trading/issues)，用英文写明复现步骤
- **网站与联系方式**：[ml4trading.io](https://ml4trading.io?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home)

---

<a id="license"></a>

## 许可证

代码：[MIT License](LICENSE) · 书籍内容：© 2026 Stefan Jansen，保留所有权利。

`data/equities/market/sp500/daily_bars.parquet` 的版权归 AlgoSeek LLC 所有，经 AlgoSeek 许可，在此再分发给本书读者。AlgoSeek 保留该文件的全部权利；发布任何基于该文件的内容时，请注明来源为 [algoseek.com](https://algoseek.com)。MIT 许可证适用于代码，不适用于这个文件。参见 [data/README.md](data/README.md#attribution)。

<p align="center">
  <a href="https://amzn.to/4eigy2F">获取本书</a> •
  <a href="https://ml4trading.io?utm_source=github&utm_medium=readme&utm_campaign=ml4t_resources&utm_content=readme_resources_home">ml4trading.io</a> •
  <a href="https://github.com/stefan-jansen/machine-learning-for-trading">GitHub</a>
</p>
