<a id="chapter-1-the-process-is-your-edge"></a>

# 第 1 章：流程就是你的优势

本章确立一个核心观点：在交易中，持久表现与其说取决于选择复杂模型，不如说取决于维持一套能够承受市场变化、信号噪声和现实摩擦的严谨研究流程。本章提供描述市场变化的实用术语，说明近期冲击为什么暴露出脆弱假设，并把面向交易的机器学习重新界定为适应问题，而不是模型选择竞赛。

<a id="learning-objectives"></a>

## 学习目标

* 区分结构突变、市场状态、数据漂移、概念漂移与在线检测，并解释静态交易模型为什么会在变化市场中退化。
* 解释 ML4T 从研究到生产的工作流，包括数据基础设施、范围不变量、迭代研究模块，以及从实盘交易返回研究环节的反馈闭环。
* 定义探索与确认之间的证据边界，并解释试验日志、封存留出集和选择感知评估如何保护研究完整性。
* 说明因果推断和生成式 AI 如何嵌入一套有纪律的交易工作流，包括它们带来的主要收益和新增失效模式。
* 运用市场状态分析、可实现性检查和监控逻辑诊断策略脆弱性，并根据独立研究者或机构环境调整流程。

<a id="sections"></a>

## 章节结构

<a id="11-why-process-discipline-matters"></a>

### 1.1 流程纪律为何重要

本节确立本章的核心观点：在交易中，持久表现与其说取决于选择复杂模型，不如说取决于维持一套能够承受市场变化、信号噪声和现实摩擦的严谨研究流程。本节提供描述市场变化的实用术语，说明近期冲击为什么暴露出脆弱假设，并把面向交易的机器学习重新界定为适应问题，而不是模型选择竞赛。

<a id="12-introducing-the-ml4t-workflow"></a>

### 1.2 介绍 ML4T 工作流

本节介绍全书的核心框架：一套建立在时点正确的数据基础设施之上的研究到生产工作流，包括明确的范围规则、迭代式特征与模型开发、符合现实的策略设计、规范的部署过程和持续监控。它把交易研究变成一个受管理的生命周期，具有可审计产物、清晰交接，以及探索与确认之间的明确边界。

<a id="13-causal-inference-and-generative-ai-in-the-workflow"></a>

### 1.3 工作流中的因果推断与生成式 AI

本节把两类现代方法放进工作流，而不是当作独立潮流。因果推断用于明确机制、假设和诊断；生成式 AI 用于扩展研究与非结构化数据处理，同时也会引入泄漏、幻觉和流程膨胀等新风险。本节说明，新工具不会取代研究纪律，反而会提高纪律的价值。

<a id="14-keeping-up-with-changing-market-regimes"></a>

### 1.4 跟踪变化中的市场状态

本节把非平稳性转化为可操作的问题。市场状态概念可用于解释、稳健性检验和实盘监控，但市场状态首先是一种风险视角，不是可靠的择时信号。因子与宏观示例使这一点具体化：只有当状态方法能够识别不利环境，并将其与预先定义的风险操作相连接时，才真正有用。

- [`factor_regimes`](factor_regimes.ipynb)：使用 AQR Century of Factor Premia 数据集中的因子收益，通过高斯混合模型（GMM）演示无监督市场状态识别。
- [`macro_regimes`](macro_regimes.ipynb)：使用 FRED 宏观经济指标演示无监督市场状态识别，并用 S&P 500 波动率与回撤进行验证。

<a id="15-independent-versus-institutional-workflows-in-the-real-world"></a>

### 1.5 现实中的独立研究与机构工作流

本节把工作流放进真实的操作环境。机构受益于内置的摩擦与审查；独立研究者则必须通过文档、检查点和明确的停止条件建立自己的治理机制。读者可以据此判断个人研究者容易在哪些地方失守、仍能在哪些方面竞争，以及可复用基础设施如何随时间积累研究质量。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 01_process_is_edge/<notebook>.py

# 测试模式（Papermill 会缩减数据量）
uv run pytest tests/test_chapter_notebooks.py -v -k "01_process_is_edge"
```

<a id="references"></a>

## 参考文献

- **Alex Botte and Doris Bao** (2021). [A Machine Learning Approach to Regime Modeling](https://www.twosigma.com/articles/a-machine-learning-approach-to-regime-modeling/).
- **Andrew Ang and Geert Bekaert** (2002). [International Asset Allocation With Regime Shifts](https://doi.org/10.1093/rfs/15.4.1137). *Review of Financial Studies*.
- **Andrew W. Lo** (2004). [The Adaptive Markets Hypothesis: Market Efficiency from an Evolutionary Perspective](https://papers.ssrn.com/abstract=602222).
- **Antti Ilmanen et al.** (2021). [How Do Factor Premia Vary Over Time? A Century of Evidence](https://doi.org/10.2139/ssrn.3400998).
- **A. Sinem Uysal and John M. Mulvey** (2021). [A Machine Learning Approach in Regime-Switching Risk Parity Portfolios](https://doi.org/10.3905/jfds.2021.1.057). *The Journal of Financial Data Science*.
- **Bernhard Schölkopf et al.** (2021). [Towards Causal Representation Learning](https://doi.org/10.48550/arXiv.2102.11107).
- **Blanka Horvath et al.** (2021). [Clustering Market Regimes Using the Wasserstein Distance](https://doi.org/10.2139/ssrn.3947905).
- **Campbell R. Harvey et al.** (2016). [...and the Cross-Section of Expected Returns](https://doi.org/10.1093/rfs/hhv059). *Review of Financial Studies*.
- **Darrell Duffie** (2020). [Still the World's Safe Haven? Redesigning the U.S. Treasury Market After the COVID-19 Crisis](https://www.brookings.edu/wp-content/uploads/2020/05/WP62_Duffie_v2.pdf).
- **David Easley et al.** (2012). [The Volume Clock: Insights into the High Frequency Paradigm](https://doi.org/10.2139/ssrn.2034858).
- **Frank J. Fabozzi and Caleb C. Stenholm** (2025). [Strategic Discipline: How Asset Management Mirrors Military Operations](https://doi.org/10.3905/jpm.2025.1.769). *The Journal of Portfolio Management*.
- **Frank J. Fabozzi et al.** (2024). [Paradigm Shift: Embracing Holism in Causal Modeling for Investment Applications](https://doi.org/10.3905/jpm.2024.51.1.159). *The Journal of Portfolio Management*.
- [Gartner Says Nearly Half of CIOs Are Planning to Deploy Artificial Intelligence](https://www.gartner.com/en/newsroom/press-releases/2018-02-13-gartner-says-nearly-half-of-cios-are-planning-to-deploy-artificial-intelligence).
- **James Ryseff et al.** (2024). [The Root Causes of Failure for Artificial Intelligence Projects and How They Can Succeed: Avoiding the Anti-Patterns of AI](https://www.rand.org/pubs/research_reports/RRA2680-1.html).
- **Judea Pearl** (2019). [The seven tools of causal inference, with reflections on machine learning](https://doi.org/10.1145/3241036). *Communications of the ACM*.
- **Justina Lee** (2025). [Man Group Says Agentic AI Is Now Devising Quant Trading Signals](https://www.bloomberg.com/news/articles/2025-07-10/man-group-says-agentic-ai-is-now-devising-quant-trading-signals). *Bloomberg.com*.
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.
- **Marcos Lopez de Prado et al.** (2024). [The Case for Causal Factor Investing](https://doi.org/10.2139/ssrn.4774522).
- **Marcos López de Prado** (2018). The 10 Reasons Most Machine Learning Funds Fail. *The Journal of Portfolio Management*.
- **Marcos López de Prado and Vincent Zoonekynd** (2025). [Correcting the Factor Mirage: A Research Protocol for Causal Factor Investing](https://doi.org/10.3905/jpm.2025.1.794). *The Journal of Portfolio Management*.
- **Martin Luk** (2023). [Generative AI: Overview, Economic Impact, and Applications in Asset Management](https://doi.org/10.2139/ssrn.4574814).
- **Robert D. Arnott et al.** (2018). [A Backtesting Protocol in the Era of Machine Learning](https://doi.org/10.2139/ssrn.3275654).
- **Robin Marshall** (2023). [The remarkable harmony between stocks and bonds](https://www.lseg.com/en/insights/ftse-russell/marriage-inconvenience-remarkable-harmony-between-stocks-and-bonds).
- **Shihao Gu et al.** (2020). [Empirical Asset Pricing via Machine Learning](https://doi.org/10.1093/rfs/hhaa009). *The Review of Financial Studies*.
- **Stefano Giglio et al.** (2022). [Factor Models, Machine Learning, and Asset Pricing](https://doi.org/10.1146/annurev-financial-101521-104735). *Annual Review of Financial Economics*.
- **Stefan Studer et al.** (2021). [Towards CRISP-ML(Q): A Machine Learning Process Model with Quality Assurance Methodology](https://doi.org/10.3390/make3020020). *Machine Learning and Knowledge Extraction*.
- **Ziang Fang and Jason Moore** (2025). What AI Can (and Can't Yet) Do for Alpha.
