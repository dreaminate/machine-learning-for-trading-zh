<a id="chapter-26-mlops-and-governance"></a>

# 第 26 章：MLOps 与治理

模型已经通过所有回测，第 25 章的部署验证也已使系统上线，真实资金正在其中运行。接下来的问题是如何让系统持续正常工作，并在无法正常工作时安全地失败。所有已部署的模型都会衰退：市场状态会转换，竞争者会发现相似信号，模型学到的关系也会逐渐减弱。交易运营能够盈利还是损失资本，往往取决于衰退被发现得有多快，以及系统的响应有多安全。

本章构建部署后的基础设施，体现生产级系统与研究原型的区别。核心诊断框架是第 26.1 节的故障分类：*技术故障*属于验证问题（相同输入产生不同输出）；*统计故障*属于性能问题（相同输出不再能预测收益）。混淆二者会浪费时间和资金。随后本章构建三个层次：检测（滚动指标、漂移诊断、在线检测器）、响应（影子模式、A/B 测试、分阶段发布）和自动安全控制（多级熔断器）。辅助 MLOps 技术栈（特征存储、注册表、CI/CD）被视为配套基础设施，应根据团队成熟度调整到合适规模，而不是整套照搬。

七个 Notebook 都使用 `us_equities_panel` 案例研究中的真实产物：留出集边界、已保存的预测序列、特征面板，以及记录每次训练运行的 SQLite 注册表。熔断器 Notebook 使用 SPY 在 2020 年抛售期间的真实走势来驱动市场风险规则；只有延迟序列是合成的，因为本仓库没有记录系统延迟的数据。经纪商连接不在本章范围内。

每个 Notebook 都在 `parameters` 单元中定义设置，并在“设置”部分说明每个参数的作用，因此可以更改窗口、阈值和模型配置，而无需修改读取这些参数的代码。

<a id="learning-objectives"></a>

## 学习目标

1. 区分技术流水线偏离与统计性能衰退，并选择相应的诊断和响应流程。
2. 构建实时监控框架，综合使用数据完整性门槛、滚动性能指标、回测与实盘比较，以及执行质量检查。
3. 对生产产物应用漂移诊断，包括 PSI、K-S、基于 SHAP 的特征监控，以及 ADWIN 类方法和 DDM 等在线检测器。
4. 设计安全的模型更新流程，使用影子模式、现有模型与候选模型评估、明确的晋级标准、分阶段发布门槛，以及经过测试的回滚流程。
5. 在交易、策略、投资组合和系统各层实现多级熔断器，并明确恢复和人工覆盖的纪律。
6. 评估并合理配置配套 MLOps 技术栈，包括特征存储、数据版本管理与血缘、模型注册表、实验跟踪和 CI/CD 控制。

<a id="chapter-sections"></a>

## 章节内容

| §    | 标题 | 核心内容 |
|------|---------------------------------------|----------------------------------------------------------------------------------------------------------|
| 26.1 | 实盘交易故障的两个来源 | 统领本章其余内容的技术故障与统计故障分类。 |
| 26.2 | 性能监控 | 滚动指标、告警阈值、仪表板，以及回测到实盘的实现比率。 |
| 26.3 | 漂移检测 | 使用 PSI / K-S 检测数据漂移，使用 SHAP 监控特征漂移，使用 ADWIN 类方法和 DDM 检测概念漂移。 |
| 26.4 | 安全的模型更新 | 影子模式、设置资金上限的 A/B 测试、分阶段发布，并以明确的晋级标准和回滚机制把关。 |
| 26.5 | 熔断器与安全 | 多层熔断器（亏损、持仓、异常、基础设施）以及关闭 / 打开 / 半开生命周期。 |
| 26.6 | MLOps 基础设施概述 | 根据运行成熟度合理配置特征存储、数据版本管理、模型注册表和 CI/CD。 |
| 26.7 | 总结 | 从检测到响应再到自动安全控制的三层治理模型。 |

<a id="notebooks"></a>

## Notebook

<a id="detection-262263"></a>

### 检测（§26.2–§26.3）

| Notebook | 教学内容 |
|---------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`01_drift_monitoring`](01_drift_monitoring.ipynb) | 使用案例研究留出集的预测序列，构建 Figure 26.2 对应的四面板漂移仪表板：逐个特征计算总体稳定性指数，比较模型发布时与最新预测分数的密度，并跟踪滚动信息系数和命中率。先验证特征面板，再计算任何漂移统计量，以区分数据源故障与真实分布变化；同时并列查看稳定性指数和 Kolmogorov-Smirnov 检验，而不是用前者替代后者。每个告警阈值都是明确声明的参数，并说明为何采用该数值。**需要留出集预测数据；该案例研究的注册表目前尚无此数据。** |
| [`02_online_drift_detection`](02_online_drift_detection.ipynb) | 对两个线性配置一年的真实预测误差运行两个序贯检测器：针对误差幅度的双窗口均值变化检验，以及采用漂移检测方法思路的坏日频率监控器。每个检测器都在未用于评判的时段内校准；随后将告警与基于上一年校准的波动率代理指标对照，并在衡量每次告警与最近一次剧烈波动事件之间的距离时保留正负方向。比较两个检测器的行为前，先断言这两个配置确实对应不同的数据序列。 |

<a id="response-264"></a>

### 响应（§26.4）

| Notebook | 教学内容 |
|---------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`03_safe_model_rollout`](03_safe_model_rollout.ipynb) | 使用真实预测产物，让候选模型以影子模式与已部署模型对照运行，并应用五项晋级门槛；各项阈值在评估开始前固定。标准包括最低 Sharpe 改善幅度（而非仅要求改善为正）、最低观测窗口，以及两项检查，用于确认候选模型仍在交易同一类投资组合。晋级决定直接依据门槛，因此重建案例研究后，Notebook 会报告实际得到的结果。门槛未通过就停止：只有全部标准均满足后，才开始 A/B 测试和分阶段投入资金。 |

<a id="automated-safety-265"></a>

### 自动安全控制（§26.5）

| Notebook | 教学内容 |
|----------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`04_circuit_breakers`](04_circuit_breakers.ipynb) | 构建一个关闭 / 打开 / 半开状态机，并在其上实现四项停机规则：相对于运行中峰值的回撤、单个交易时段内的亏损、连续亏损时段，以及系统延迟。半开状态是本 Notebook 要探讨的关键设计决策，因为按计时器自动关闭熔断器，会让交易在导致停机的问题仍存在时恢复。管理器日志会记录每次状态转换，而不只记录触发时刻，因此操作者事后可以重建停机过程。市场风险规则使用 SPY 在 2020 年抛售期间的真实走势驱动；基础设施熔断器则使用合成延迟序列。 |

<a id="mlops-infrastructure-266"></a>

### MLOps 基础设施（§26.6）

| Notebook | 教学内容 |
|----------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`05_feast_feature_store`](05_feast_feature_store.ipynb) | 以案例研究自身的特征表为对象，手动构建特征存储会自动完成的控制逻辑：带实体键、事件时间戳和生存时间的特征视图；受保护的时点离线连接，拒绝越过留出集边界；模拟实时系统会发出的 as-of 查询；以及量化一次会话的前瞻信息会如何影响服务端特征向量。 |
| [`05b_feast_live`](05b_feast_live.ipynb) | 对同一批产物端到端运行 Feast，并逐个特征将其结果与手写连接进行核对。核对本身就是重点：特征存储是通过配置而非编写来构建的，因此时间戳字段或生存时间配置错误，仍可能让存储正常运行却给出错误答案。先将事件集限制为两个数据源都拥有的键，因为存储会向前延续最后一个值，而精确键连接不会。需要 `feast>=0.40`。 |
| [`06_mlflow_experiments`](06_mlflow_experiments.ipynb) | 将案例研究注册表作为实验跟踪器读取，并据此重建可搜索的运行目录；将目录中的一行追溯到使运行可复现的文件；随后把相同目录记录到 MLflow，并检查其查询是否按相同顺序返回相同运行。将排名与选择分开：按信息系数排序描述的是预测表现，并不决定部署选择。 |

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 生产运行（在仓库根目录执行）
uv run python 26_mlops_governance/01_drift_monitoring.py

# 测试模式（通过 Papermill 减少数据量）
uv run pytest tests/test_chapter_notebooks.py -v -k "26_mlops_governance"

# 执行 Notebook 并保留输出
uv run jupyter nbconvert --to notebook --execute --inplace \
  26_mlops_governance/01_drift_monitoring.ipynb
```

执行这些 Notebook 时，不要设置 `MPLBACKEND=Agg` 或 `PLOTLY_RENDERER=json`。任一设置都会抑制执行后的 Notebook 本应保留的图形。

<a id="dependencies"></a>

## 依赖

**前置章节**：

* 第 11 章（ML 流水线）：本章持续使用的注册表结构（`training_runs`、`prediction_sets`、`backtest_runs`）。
* 第 16 章（策略模拟）：`06_mlflow_experiments` 读取的基准回测指标。
* 第 19 章（风险管理）：§26.5 复用的回撤和限制框架。
* 第 25 章（实盘交易系统）：本监控流程之前的部署验证。

**后续引用**：无。第 26 章结束实现部分；第 27 章将讨论完整流水线作为一个持续验证的系统运行后，系统化优势会是什么样子。

**主要外部库**：§26.6 实时集成所需的 Feast (>= 0.40)、用于实验跟踪的 MLflow (3.x)、用于 Kolmogorov-Smirnov 检验的 SciPy，以及用于加载器、指标和案例研究注册表接口的 `ml4t-data`、`ml4t-diagnostic` 库。

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [假设检验与 p 值](https://ml4trading.io/primer/hypothesis-testing-and-p-values/)

**进阶**

- [交易系统中的现有模型、挑战模型与影子评估](https://ml4trading.io/primer/champion-challenger-evaluation-and-shadow-mode-in-trading-systems/)
- [漂移检测与触发规则设计](https://ml4trading.io/primer/drift-detection-and-trigger-design/)
- [训练与服务偏差、时点连接和特征库](https://ml4trading.io/primer/training-serving-skew-point-in-time-joins-and-feature-stores/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- Bailey, David H., and Marcos López de Prado. 2014. ["The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality."](https://doi.org/10.2139/ssrn.2460551) SSRN.
- Bifet, Albert, and Ricard Gavaldà. 2007. ["Learning from Time-Changing Data with Adaptive Windowing."](https://doi.org/10.1137/1.9781611972771.42) *Proceedings of the 2007 SIAM International Conference on Data Mining*.
- Board of Governors of the Federal Reserve System. 2011. [*Supervisory Guidance on Model Risk Management — SR Letter 11-7*.](https://www.federalreserve.gov/supervisionreg/srletters/sr1107.htm)
- Capponi, Agostino, Chengpiao Huang, J. Antonio Sidaoui, Kaizheng Wang, and Jiacheng Zou. 2025. ["The Nonstationarity-Complexity Tradeoff in Return Prediction."](https://doi.org/10.2139/ssrn.5980654) SSRN.
- Gama, João, Pedro Medas, Gladys Castillo, and Pedro Rodrigues. 2004. ["Learning with Drift Detection."](https://doi.org/10.1007/978-3-540-28645-5_29) *Advances in Artificial Intelligence – SBIA 2004*.
- Harvey, Campbell R., Yan Liu, and Heqing Zhu. 2016. ["…and the Cross-Section of Expected Returns."](https://doi.org/10.1093/rfs/hhv059) *Review of Financial Studies* 29 (1): 5–68.
- Hinder, Fabian, Valerie Vaquet, and Barbara Hammer. 2023. ["One or Two Things We know about Concept Drift — A Survey on Monitoring Evolving Environments."](https://doi.org/10.48550/arXiv.2310.15826) arXiv:2310.15826.
- Korn, Olaf, Philipp M. Möller, and Christian Schwehm. 2022. ["Drawdown Measures: Are They All the Same?"](https://doi.org/10.3905/jpm.2022.1.346) *The Journal of Portfolio Management* 48 (5): 104–120.
- Lopez de Prado, Marcos, Alexander Lipton, and Vincent Zoonekynd. 2025. ["How to Use the Sharpe Ratio."](https://doi.org/10.2139/ssrn.5520741) SSRN.
- Lu, Jie, Anjin Liu, Fan Dong, Feng Gu, Joao Gama, and Guangquan Zhang. 2018. ["Learning under Concept Drift: A Review."](https://doi.org/10.1109/TKDE.2018.2876857) *IEEE Transactions on Knowledge and Data Engineering*.
- Lundberg, Scott M., and Su-In Lee. 2017. ["A Unified Approach to Interpreting Model Predictions."](http://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions.pdf) *NeurIPS 30*.
- McLean, R. David, and Jeffrey Pontiff. 2016. ["Does Academic Research Destroy Stock Return Predictability?"](https://doi.org/10.1111/jofi.12365) *Journal of Finance* 71 (1): 5–32.
- Paleyes, Andrei, Raoul-Gabriel Urma, and Neil D. Lawrence. 2023. ["Challenges in Deploying Machine Learning: A Survey of Case Studies."](https://doi.org/10.1145/3533378) *ACM Computing Surveys* 55 (6): 1–29.
- Sculley, D., Gary Holt, Daniel Golovin, Eugene Davydov, Todd Phillips, Dietmar Ebner, Vinay Chaudhary, Michael Young, Jean-François Crespo, and Dan Dennison. 2015. ["Hidden Technical Debt in Machine Learning Systems."](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) *NeurIPS 28*.
- Studer, Stefan, Thanh Binh Bui, Christian Drescher, Alexander Hanuschkin, Ludwig Winkler, Steven Peters, and Klaus-Robert Müller. 2021. ["Towards CRISP-ML(Q): A Machine Learning Process Model with Quality Assurance Methodology."](https://doi.org/10.3390/make3020020) *Machine Learning and Knowledge Extraction* 3 (2): 392–413.
- Varma, Samir. 2025. ["The False Promise of Drawdown Rules: New Evidence and a Better Framework."](https://doi.org/10.3905/jpm.2025.1.765) *The Journal of Portfolio Management* 52 (1): 145–161.
