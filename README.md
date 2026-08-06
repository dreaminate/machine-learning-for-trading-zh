# 面向交易的机器学习（第 3 版）

**从数据获取到实盘执行，构建、检验并部署由机器学习驱动的交易策略。**

本仓库托管 [*Machine Learning for Trading, 3rd Edition*](https://amzn.to/4eigy2F) 的配套代码，作者为 [Stefan Jansen](https://www.linkedin.com/in/applied-ai/)。第三版是一次从底层重建：全书围绕一条端到端工作流展开，即如何定义一个研究想法，并通过迭代把它发展成一套能运行，并能经受真实市场检验的策略。

> 这是由 `dreaminate` 维护的中文学习版。翻译覆盖文档、Notebook 说明文本、Python 注释和文档字符串；代码逻辑、技术标识、命令、路径、链接与原作者署名均予以保留。上游英文仓库：[stefan-jansen/machine-learning-for-trading](https://github.com/stefan-jansen/machine-learning-for-trading)。

- [九个案例研究](https://www.ml4trading.io/case-studies/) 贯穿全书 27 章，覆盖从原始数据、特征、模型、回测、成本、风险到部署的完整流程。
- **生成式 AI** 与 **自主智能体** 是本版新增主题，并贯穿这条工作流，把检索增强生成、知识图谱和多智能体系统引入金融研究。
- [配套网站](https://ml4trading.io) 提供 [112 篇概念短文](https://ml4trading.io/primer/)、[56 个 agent skill](https://ml4trading.io/skills/) 以及 [6 个生产级 Python 库](https://ml4trading.io/libraries/)，用于支撑工作流中的关键环节。

<p align="center">
  <a href="https://amzn.to/4eigy2F"><img src="assets/cover.png" width="45%" alt="《面向交易的机器学习》第 3 版封面"></a>
</p>

## 新增：直播课程与短课

第三版首次配套 **直播 cohort 课程**、实操 **workshop** 和免费 **lightning lesson**，均由 Stefan 在 [Maven](https://maven.com/stefan-jansen) 讲授；完整排期见 [courses page](https://ml4trading.io/courses/)。

- **[Machine Learning for Trading: From Research to Production](https://maven.com/stefan-jansen/research-to-production)**：旗舰直播 cohort 课程。课程从一个研究想法出发，沿着全书的端到端工作流，把它推进到一套已部署、可监控的策略，并提供直接反馈。**首期 cohort 于 2026 年 7 月 6 日星期一开始，报名于 2026 年 7 月 3 日星期五截止。**
- **[Getting Stuff Done with Coding Agents](https://maven.com/p/8394ac/getting-stuff-done-with-coding-agents?utm_medium=ll_share_link&utm_source=instructor)**：关于如何把 coding agent 用于实际工作的免费短课。
- **[Building Multi-Agent Forecasting Systems](https://maven.com/stefan-jansen/forecasting-agents)**：实操 workshop，主题是构建预测智能体闭环：为金融研究搭建可审计、可辩论驱动的多智能体系统。

<p align="center">
  <a href="https://youtu.be/Ksxv9QVZSOo"><img src="assets/course-trailer.jpg" width="60%" alt="课程概览：Machine Learning for Trading - From Research to Production"></a>
</p>

---

## 第三版的新内容

全书追踪一条完整路径：从数据基础设施和策略研究开始，跨过区分调参与评估的 *证据边界*，进入部署与监控；当策略 edge 衰减时，再通过反馈闭环决定重训、暂停或退役。

<p align="center">
  <img src="assets/workflow.png" width="90%" alt="ML4T 工作流：数据基础设施、策略研究、区分调参与评估的证据边界、部署，以及重训/暂停/退役反馈闭环">
</p>

前两版更多是按技术主题推进；第三版则把同一条流程从头到尾跑通，并加入大量新内容：

- **更宽的模型工具箱**：从梯度提升（XGBoost、LightGBM、CatBoost）到深度时间序列架构（PatchTST、iTransformer、TSMixer、TCN、Mamba），再到更新的表格模型与潜在因子模型（TabPFN、TabM、条件/监督自编码器）。
- **专门的策略设计章节**：交易成本和风险管理现在都是完整章节。两者在前版中并不存在；本版把它们与组合构建、策略综合放在一起，使原始信号能被推进到一个经过头寸规模、成本和风险约束处理的组合。
- **完整的生产链路**：实盘交易系统（Interactive Brokers、Alpaca、QuantConnect）、MLOps 与治理（漂移检测、安全发布、熔断器、特征库、实验追踪），以及运行策略时必须面对的运营现实，而不仅是构建策略。
- **生成式 AI**：基于 SEC 文件的检索增强生成、知识图谱与 Graph RAG，以及自主多智能体研究系统。
- **因果机器学习**：Double ML、贝叶斯结构时间序列和因果发现，用于区分真实效应与伪相关。
- **强化学习**：最优执行、带库存约束的做市，以及深度对冲。
- **合成金融数据**：TimeGAN、Tail-GAN、Sig-CWGAN 和基于扩散模型的生成器，用于在历史样本不足时做稳健性验证。

方法论严谨性在本书中是一等主题，而不是事后补充。全书明确划分探索与确认之间的 *证据边界*，通篇使用 walk-forward 交叉验证，并正面处理多重检验和过拟合问题。多数回测正是在这些问题上被静默地失效。本书使用 Deflated Sharpe Ratio、Rademacher Anti-Serum、White's Reality Check 等工具，并引入 conformal prediction 来给出更诚实的不确定性估计。

数据层迁移到 **Polars**，以获得快速、表达式驱动的数据处理能力；每章都提供 **可复现的 Docker 环境**，确保结果能跨机器复现。建模与可视化栈包括 PyTorch、LightGBM、Optuna 和 Plotly。

### 九个案例研究

第三版的结构核心是贯穿全书的 **九个案例研究**。ETF、加密永续合约、日内股票、期权、外汇、期货和股票因子面板，都会沿着 *同一条* 流水线推进：从原始数据和标签，到特征、模型、回测、成本、风险 overlay，以及最终的部署评估。用一套严格流程处理九类差异很大的市场，能清楚看到它何时有效、何时失效，以及原因是什么。

| 案例研究 | 资产类别 | 频率 | 研究内容 |
|----------|----------|------|----------|
| ETF | 多资产 ETF | 日频 | 100 只 ETF 的跨资产动量与均值回复 |
| Crypto Perps | 加密资产 | 8 小时 | 永续合约资金费率套利 |
| NASDAQ-100 | 股票 | 15 分钟 | 基于订单流和限价订单簿的日内微观结构信号 |
| S&P 500 Equity + Options | 股票 + 期权 | 日频 | 用隐含波动率特征增强选股 |
| US Firm Characteristics | 股票 | 月频 | 公司层面特征面板（规模、价值、动量、质量） |
| FX Pairs | 外汇 | 日频 | 主要货币对的 carry 与动量 |
| CME Futures | 期货 | 日频 | 商品和金融期货的期限结构与展期收益信号 |
| S&P 500 Options | 期权 | 日频 | 纯期权策略（跨式、delta 对冲头寸） |
| US Equities | 股票 | 日频 | 美国股票大横截面与经典因子暴露 |

### 112 个概念 primer

这些免费概念说明覆盖本书依赖的每个核心思想。每一部分都链接到完整列表；下面只列若干代表性主题：

- [Foundations](https://ml4trading.io/primer/)：8 个主题，覆盖限价订单簿机制、双时态数据模型，以及模拟器必须复现的金融 stylized facts。
- [Research Design and Feature Engineering](https://ml4trading.io/primer/)：21 个主题，包括因子研究中的多重检验、分数阶差分，以及金融序列的路径签名。
- [Model Development](https://ml4trading.io/primer/)：22 个主题，包括正则化几何、金融中的 conformal prediction，以及 double machine learning 的机制。
- [Strategy Implementation](https://ml4trading.io/primer/)：27 个主题，从 Deflated Sharpe Ratio、层次风险平价到 Almgren-Chriss 最优执行。
- [Advanced AI](https://ml4trading.io/primer/)：8 个主题，例如马尔可夫决策过程、policy-gradient theorem，以及事件预测中的 proper scoring rules。
- [Production](https://ml4trading.io/primer/)：2 个主题，包括 champion-challenger 评估，以及特征库中的 training-serving skew。
- [Cross-cutting concepts](https://ml4trading.io/primer/)：20 个贯穿全书的构件，例如动量与均值回复、bias-variance tradeoff，以及 walk-forward validation。

### 56 个 Agent Skills

这些是可复用、有护栏的 coding agent 任务，每个任务内置针对前视偏差、数据泄漏和多重检验错误的防护。每个类别都链接到完整集合；下面列出部分范围：

- [Concepts](https://ml4trading.io/skills/)：10 个 skill，包括前视偏差、数据泄漏和信息系数。
- [Data Acquisition](https://ml4trading.io/skills/)：7 个 skill，覆盖数据拉取、bar 构建和数据验证。
- [Feature Engineering](https://ml4trading.io/skills/)：10 个 skill，包括特征计算、三重障碍标签和特征选择。
- [Evaluation & Validation](https://ml4trading.io/skills/)：8 个 skill，从 walk-forward CV、purging-and-embargo 到 Deflated Sharpe Ratio。
- [Backtesting](https://ml4trading.io/skills/)：5 个 skill，例如运行回测、成本模型和 tear sheet。
- [Portfolio Management](https://ml4trading.io/skills/)：5 个 skill，包括头寸规模、风险指标和 kill switch。
- [Infrastructure](https://ml4trading.io/skills/)：4 个 skill，例如规范 schema、registry 系统和 Polars 模式。
- [Workflows](https://ml4trading.io/skills/)：5 个 skill，覆盖因子研究、模型验证和生产就绪度。
- [Production](https://ml4trading.io/skills/)：2 个 skill，分别是实盘交易与监控告警。

---

## ML4T 库

本书 notebook 建立在六个生产级 Python 包之上。每个包都可独立使用并有文档，对应工作流中的一个阶段：

| 库 | 阶段 | 功能 |
|----|------|------|
| [`ml4t-data`](https://ml4trading.io/docs/data/) | 数据 | 用统一接口对接 19+ 数据源，获取市场数据 |
| [`ml4t-engineer`](https://ml4trading.io/docs/engineer/) | 信号 | 特征、标签、alternative bars，以及防泄漏的数据集准备 |
| [`ml4t-models`](https://ml4trading.io/docs/models/) | 模型 | 金融原生潜在因子、SDF、直接预测与组合学习 |
| [`ml4t-diagnostic`](https://ml4trading.io/docs/diagnostic/) | 评估 | 特征验证、策略诊断与 Deflated Sharpe Ratio |
| [`ml4t-backtest`](https://ml4trading.io/docs/backtest/) | 策略 | 具备现实执行约束的事件驱动回测 |
| [`ml4t-live`](https://ml4trading.io/docs/live/) | 部署 | 集成券商接口的生产交易系统 |

---

全书由导论和结尾章节包住六个与工作流对齐的部分。随着各部分发布，章节标题会链接到对应指南；其余章节将在后续几周逐步补齐。

## 导论

### [1. 流程就是你的 Edge](01_process_is_edge/)

为什么流程纪律比模型复杂度更重要。本章把 ML4T 工作流作为 research-to-production 系统引入，覆盖基于因子收益和宏观指标的 regime detection，以及区分探索与确认的证据边界。

## 第一部分：金融数据（第 2-5 章）

这是后续章节的市场、工具和基础设施：数据源分类、把原始交易所消息转换成可用于特征工程的 bars、point-in-time 基本面，以及用于稳健验证的合成历史。

### [2. 金融数据宇宙](02_financial_data_universe/)

市场数据、基本面数据和另类数据的分类框架。章节覆盖八类资产，量化 survivorship bias，评测存储格式（Parquet、DuckDB、kdb+、TimescaleDB），并建立全书使用的数据质量框架。

### [3. 市场微观结构](03_market_microstructure/)

从原始交易所消息到可用于特征工程的 bars。章节解析 NASDAQ ITCH，从多个数据源重建限价订单簿，验证 Lee-Ready 交易方向分类，并比较 bar sampling 方法；其中 dollar bars 给出最好的收益正态性。

### [4. 基本面与另类数据](04_fundamental_alternative_data/)

面向 SEC EDGAR 文件的 point-in-time 流水线、跨标识符系统的实体解析、宏观和商品基本面，以及另类数据评估；包括链上加密基本面和预测市场（Kalshi、Polymarket）。

### [5. 合成金融数据](05_synthetic_data/)

生成替代市场历史，以做稳健性验证。章节实现 TimeGAN、Tail-GAN、Sig-CWGAN、Diffusion-TS 与基于 LLM 的表格数据生成，并用 fidelity-utility-privacy 框架评估。

## 第二部分：研究设计与特征工程（第 6-10 章）

先定义交易问题，再把数据转换成可供模型学习的信号：研究设计、标签、特征，以及决定模型究竟能学到什么的评估。

### [6. 策略研究框架](06_strategy_definition/)

在建模前定义交易游戏：交易域规则、决策日程、成本模型、评估协议和运行日志。章节介绍九个案例研究，以及锚定第 7-20 章的 walk-forward 交叉验证纪律。

### [7. 定义学习任务](07_defining_the_learning_task/)

标签工程（forward returns、triple-barrier、trend scanning）、单变量特征评估（信息系数、分位数组合分析、可行性筛选）、多重检验控制（BH-FDR、Deflated Sharpe Ratio），以及因果合理性检查。

### [8. 金融特征工程](08_financial_features/)

来自价格数据的五类特征（动量、反转、波动率、流动性、微观结构）、结构性和跨工具特征（收益率曲线、期限结构、相对价值）、上下文特征（宏观 regime、日历、情绪），以及带稳健性测试的特征选择。

### [9. 基于模型的特征提取](09_model_based_features/)

从拟合模型中提取特征：平稳性诊断、Kalman filters、Fourier 和 wavelet 频谱特征、GARCH 波动率以及 HMM regime 概率，并在全流程中强制 point-in-time 正确性。

### [10. 文本特征工程](10_text_feature_engineering/)

从 bag-of-words 到 transformer：TF-IDF、Word2Vec 和 GloVe embeddings、LSTM 序列模型、FinBERT 情绪、金融 NER 微调，以及新闻收益信号构建。

## 第三部分：模型开发（第 11-15 章）

五个模型家族应用于同一组九个案例研究，每个模型都建立在线性基线之上。

### 11. 机器学习流水线

正则化线性模型（Ridge、LASSO、Elastic Net）作为后续模型必须超越的基线。章节覆盖方向预测的 logistic regression、SHAP 可解释性、用于不确定性的 conformal prediction，以及横跨九个案例研究的数据集比较。

### 12. 梯度提升与高级表格模型

XGBoost、LightGBM、CatBoost 与 Optuna 多目标调参，再加深度学习表格替代方案（TabPFN、TabM）。章节提供 TreeSHAP 可解释性和跨数据集结果，显示梯度提升在多数案例研究中是最强表格模型。

### 13. 时间序列深度学习

LSTM、N-BEATS、Transformers（PatchTST、iTransformer、TFT）、TSMixer、TCN 和 Mamba，并放在 LTSF-Linear 争论的背景下比较。章节给出从业者选择框架和跨数据集证据，说明深度学习何时有帮助、何时简单模型已经足够。

### 14. 潜在因子模型

PCA eigenportfolios、带时变载荷的 IPCA、条件/监督自编码器、对抗式 SDF 估计和收益率曲线分解，并通过跨数据集结果判断潜在因子何时增加预测价值。

### 15. 因果机器学习

Double Machine Learning 用于隔离因子 treatment effects，贝叶斯结构时间序列用于事件影响评估，因果发现方法（PCMCI、NOTEARS、VAR-LiNGAM）则应用于九个案例研究。

## 第四部分：策略实现（第 16-20 章）

从预测到可部署策略：回测、组合构建、成本、风险和策略综合。

### 16. 策略仿真

把回测视为证伪：交易协议定义、向量化与事件驱动引擎、ETF 基线策略、核心指标报告、regime 诊断，以及策略层面的过拟合控制（Deflated Sharpe Ratio、Rademacher Anti-Serum、White's Reality Check）。

### 17. 组合构建

从 scores 到 portfolios：均值-方差优化及其缺陷、层次风险平价、Kelly criterion、conformal position sizing、深度组合配置，以及跨案例研究的受控 allocator 比较。

### 18. 交易成本

成本分类、价差估计、市场冲击校准、执行算法（VWAP、TWAP、Almgren-Chriss 最优执行）、交易成本分析和实务护栏；不同资产类别的 breakeven costs 差异很大。

### 19. 风险管理

VaR/CVaR 尾部风险度量、回撤和路径风险控制、因子与行业分解、压力测试、自适应风险 overlay、深度对冲和 kill switch。风险 overlay 的有效性最终取决于具体策略。

### 20. 策略综合

九个实验揭示机器学习预测如何被转换成策略：IC-Sharpe 去相关、Fundamental Law 诊断、模型家族级联、成本生存分析、holdout 失效模式，以及从业者决策框架。

## 第五部分：高级 AI（第 21-24 章）

金融中的强化学习、大语言模型、知识图谱与自主智能体。

### 21. 面向执行与对冲的强化学习

金融问题的 MDP 形式化、DQN/PPO/SAC 算法、最优执行、带库存管理的做市、用 PFHedge 做深度对冲、用于策略恢复的 inverse RL，以及 sim-to-real gap。

### 22. 面向金融研究的 RAG

基于 SEC 文件的检索增强生成：摄取、领域专用 embeddings、带 reranking 的 hybrid retrieval、约束式 prompting、RAG 评估与失效诊断，以及向 agentic workflow 的过渡。

### 23. 知识图谱

何时图谱值得承担基础设施成本：从 SEC 文件构建 KG、用于多跳推理的 Graph RAG、ML 图特征（GNN embeddings、centrality、community detection）、金融网络，以及时间泄漏防控。

### 24. 自主智能体

智能体架构（ReAct、Tree of Thoughts、Reflexion）、记忆系统、工具契约、工程栈（LangGraph、Claude SDK）、有状态股票研究 agent、带对抗辩论的多智能体预测，以及生产可靠性。

## 第六部分：生产（第 25-26 章）

把策略推向实盘：交易系统，以及让策略持续运行的运营基础设施。

### 25. 实盘交易系统

连接研究与生产的统一框架：Interactive Brokers 和 Alpaca 集成、托管平台（QuantConnect）、订单生命周期管理、流水线验证，以及运营就绪度。

### 26. MLOps 与治理

机器学习失效分类（pipeline divergence vs performance decay）、漂移检测、安全模型发布、熔断器、特征库、实验追踪，以及金融机器学习系统所需的 MLOps 基础设施。

## 结语

### 27. 系统化 Edge

系统化投资哲学、量化职业路径、学习资源、研究前沿，以及如何构建你自己的 edge。本章与第 1 章首尾呼应：流程就是 edge。

---

## 快速开始

下面这些命令应在本机终端执行，而不是在 GitHub 网页里执行。如果不熟悉命令行，请先读 **[开始之前](docs/installation.md#before-you-begin)**。

所有命令都应 **从仓库根目录** 执行。可以用 Docker 或本地 `uv` 环境完成 clone 和安装：

```bash
git clone https://github.com/dreaminate/machine-learning-for-trading-zh.git
cd machine-learning-for-trading-zh
cp .env.example .env

docker compose pull ml4t # 方案 A：Docker（推荐）
pip install uv && uv sync # 方案 B：本地 uv 环境
```

平台相关安装（Linux、Windows WSL2、macOS）和 GPU 说明见 **[安装指南](docs/installation.md)**。Windows 读者请注意：必须先让 WSL2 正常工作，再安装 Docker Desktop；重启不是可选步骤。

**下载数据。** 多数 notebook 都需要数据集；建议先从免费数据开始（无需 API keys）：

```bash
uv run python data/download_all.py --free-only
```

**[数据指南](data/README.md)** 记录了每个数据集、API key 设置、loader 和存储层级（免费层约 70 MB，完整数据约 7 GB）。

**运行 notebook。** Notebook 采用成对的 [Jupytext](https://jupytext.readthedocs.io/) 文件（`.py` 源文件 + 生成的 `.ipynb`）。可以先跑一个快速 smoke test，也可以打开 Jupyter Lab：

```bash
uv run python 01_process_is_edge/factor_regimes.py
docker compose up -d ml4t # 然后打开 http://localhost:8888
```

Papermill 参数和实验工作流见 **[Notebook 运行指南](docs/running-notebooks.md)**。

### Docker 镜像

多数 notebook 使用默认 **ml4t** 镜像；少数需要专门镜像，这些 notebook 会在开头说明。完整信息见 **[Docker 环境指南](envs/README.md)**。

| 镜像 | 覆盖范围 | 何时需要 |
|------|----------|----------|
| `ml4t` | 全部 27 章 + 9 个案例研究（CPU） | 默认使用 |
| `ml4t-gpu` | 同一个 `ml4t` 镜像，但用 NVIDIA runtime 运行（`--profile gpu`） | 深度学习章节 |
| `ml4t-py312` | Python 3.12，用于 signatory、esig、gensim、pfhedge、tfcausalimpact | 约 10 个 notebook |
| `benchmark` | 数据库客户端（TimescaleDB、ClickHouse、QuestDB、InfluxDB） | 第 2 章存储基准 |
| `rapids` | RAPIDS cuML + LightGBM CUDA（本地构建） | 第 12 章一个 GPU benchmark |

---

## 发布节奏

新章节和 notebook 会在后续几周逐步加入。可以 watch 或 star 本仓库跟进更新，并订阅每周两期的 [**Insights** newsletter](https://insights.ml4trading.io/)。

**在找第二版？** 第二版已完整并稳定保存在 `second-edition` 分支。运行 `git checkout second-edition` 后，所有内容都会与第二版书中描述的位置一致。

---

## 贡献与反馈

如果发现错误、失效链接，或有改进建议，请反馈。图书正式发布前，早期反馈尤其有价值。

- **问题反馈**：[提交 GitHub issue](https://github.com/dreaminate/machine-learning-for-trading-zh/issues)
- **网站与联系方式**：[ml4trading.io](https://ml4trading.io)

---

## 许可证

代码：[MIT License](LICENSE) · 书籍内容：© 2026 Stefan Jansen，保留所有权利。

<p align="center">
  <a href="https://amzn.to/4eigy2F">购买本书</a> •
  <a href="https://ml4trading.io">ml4trading.io</a> •
  <a href="https://github.com/stefan-jansen/machine-learning-for-trading">GitHub</a>
</p>
