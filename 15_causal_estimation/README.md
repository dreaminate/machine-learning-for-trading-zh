<a id="chapter-15-causal-machine-learning"></a>

# 第 15 章：因果机器学习

第 7 章将因果思维作为证伪筛选工具引入：使用有向无环图表示机制假设，理解混杂变量、中介变量和碰撞变量的结构作用，并进行单特征合理性检查。这些诊断都是双变量的：每次只检查一个特征，无法检测多变量混杂。本章提供通过筛选的特征进一步需要的多变量估计方法。

本章的方法要回答的问题比预测更难：对高维混杂因素进行正交化后，处理效应有多大？与数据驱动的反事实相比，一个离散事件是否确实影响了价格？在多变量系统中，哪些变量在什么滞后期影响其他变量？每个问题都需要不同的估计方法：连续处理效应使用 Double Machine Learning，离散事件使用 Bayesian Structural Time-Series，结构学习使用因果发现。每种方法都有必须明确说明并加以检验的假设。

本章反复强调：复杂的估计方法无法挽救识别失败。可信的因果研究从严格定义处理变量、结果变量、估计目标和调整集开始，经过验证与证伪，最终清楚判断哪些主张经得住检验，哪些不能成立。

<a id="learning-objectives"></a>

## 学习目标

- 从处理变量、结果变量、估计目标和反事实角度定义因果研究问题，并使用 DAG 论证可接受的调整集
- 使用安慰剂检验、敏感性分析和子样本稳定性检查等验证与证伪工具，评估因果主张是否足够稳健，能否用于交易研究
- 面对高维混杂因素时，使用 Double Machine Learning 估计连续处理变量的因果效应，同时遵守时间交叉拟合和处理前时序要求
- 使用 Bayesian Structural Time-Series 构建数据驱动的反事实，估计离散事件的影响，并评估控制序列中的外溢风险
- 使用 PCMCI、NOTEARS 和 VAR-LiNGAM 等因果发现方法生成候选结构，并将其理解为需要进一步验证的假设，而非确定的因果事实
- 区分预测信号与因果效应，并结合混杂偏差、多重检验，以及统计显著性与通过证伪检验之间的差异来解读跨数据集证据

<a id="sections"></a>

## 各节内容

<a id="151-from-theory-to-estimation"></a>

### 15.1 从理论到估计

本节将第 7.5 节的定性 DAG 评估连接到定量估计，并将三类不同的因果问题——连续处理效应、离散事件影响和结构发现——对应到各自适用的估计方法和 Python 库。

- [`01_library_overview`](01_library_overview.ipynb) — 根据问题类型、处理类型和数据结构，在 EconML、DoWhy、CausalML、Tigramite 与 causal-learn 之间选择。本 notebook 使用真实 ATE 已知的合成数据展示核心 API 模式，使这些库能够在共同基础上进行比较。

<a id="152-identification-and-validation"></a>

### 15.2 识别与验证

本节建立每种估计方法都需要遵守的通用框架：明确处理变量、结果变量和估计目标；使用 DAG 与 backdoor criterion 选择可接受的调整集；当 backdoor 调整缺乏可信度时，在工具变量、双重差分、回归不连续和事件研究反事实等替代识别设计中作出选择。

<a id="153-validation-and-refutation"></a>

### 15.3 验证与证伪

本节构建任何因果主张都必须经受的诊断流程：安慰剂和负对照检验、对遗漏混杂因素的敏感性，以及不同样本、设定和结果变量下的稳定性。还强调这些检查可以削弱主张，却无法证明主张成立。

- [`02_dowhy_causal_graph`](02_dowhy_causal_graph.ipynb) — 在加密资产资金费率场景中完整演示 DoWhy 验证流程，将同一个极端溢价处理与两个结果变量比较（前瞻收益与溢价回归）。使用 backdoor 估计、OLS+HAC 推断、按预测期限清理的训练/测试切分，以及完整的证伪检验组合，说明结果变量的选择如何影响因果结论的可信度。

<a id="154-isolating-factor-effects-with-dml"></a>

### 15.4 使用 DML 隔离因子效应

本节解释 Double Machine Learning 背后的残差对残差直觉、交叉拟合和正交得分，并将其用于 ETF 和加密资产动量、按市场状态确定仓位规模，以及因子大全验证。结果反复表明，处理混杂因素后，表面上的因子关系会减弱、发生变化或消失。

- [`03_econml_dml`](03_econml_dml.ipynb) — 估计剔除近期数据的 6-1 动量对 ETF 21 日前瞻收益的因果效应。将朴素 OLS 与 DML（EconML LinearDML 和手动实现）进行比较，演示 HAC 标准误膨胀、带隔离区的 walk-forward 交叉拟合、block-permutation 证伪，以及线性模型与梯度提升学习器下干扰模型的敏感性。
- [`04_dml_crypto_regime`](04_dml_crypto_regime.ipynb) — 将 DML 用于加密永续合约资金费率溢价 z-score 对 8 小时前瞻收益的影响，并按波动状态分析子组效应，同时进行单模型的状态交互检验。本 notebook 演示全市场状态构建、多种区块大小下的 block-permutation 证伪，以及 EconML 中 W 与 X 的区别：前者作为控制变量，后者作为效应修饰变量。
- [`05_momentum_causal_trading`](05_momentum_causal_trading.ipynb) — 使用 CausalForestDML 估计状态条件下的 CATE，并在交易成本下检验因果仓位规模相较朴素和启发式基线能否提升样本外表现。结果表明，当训练期的异质性在样本外仍持续时，因果缩放可减轻表现退化；但若信号在样本外反转，它也无法挽救该信号。
- [`11_factor_zoo_validation`](11_factor_zoo_validation.ipynb) — 使用 post-double-selection LASSO（Belloni-Chernozhukov-Hansen 2014；Feng、Giglio 和 Xiu 2020）检验哪些因子对留出的宽基 ETF 仍具有边际定价能力。该方法用 PCA 因子与管理组合候选构建因子大全，并展示：当结果变量落在控制变量的列空间内时，留出的结果变量如何打破由此产生的循环论证。
- [`02_dowhy_causal_graph`](02_dowhy_causal_graph.ipynb) — 通过比较两个结果变量下的证伪结论，也为本节关于结果变量选择的讨论提供证据。

<a id="155-measuring-event-impact-with-bayesian-structural-time-series"></a>

### 15.5 使用 Bayesian Structural Time-Series 衡量事件影响

本节从连续暴露转向离散事件，将事件研究视为构建反事实的问题。它使用 FOMC 公告展示 BSTS 能揭示哪些信息，以及当控制序列受到外溢影响时该方法会如何失效。

- [`06_fed_announcement_bsts`](06_fed_announcement_bsts.ipynb) - 使用 BSTS 对 IEF 美国国债 ETF 的四次 FOMC 公告进行事件研究。由于使用日对数收益，累计效应的单位也是收益。本 notebook 将 `tfcausalimpact` 与逐事件的控制变量作为目标检验和安慰剂检验结合起来；这些诊断没有标记出修正后的运行结果，但事件的日频时间定位和可能存在的轻微控制组外溢仍使估计依赖于模型。

<a id="156-causal-discovery-from-observational-data"></a>

### 15.6 从观测数据中发现因果结构

本节讨论因果结构未知时更困难的问题，并介绍 PCMCI、NOTEARS、VAR-LiNGAM 和 Granger 因果作为生成假设的工具，而非判定真相的机器；同时强调其结论在很大程度上取决于各自的假设。

- [`07_tigramite_time_series`](07_tigramite_time_series.ipynb) — 在四资产宏观面板（GLD、IEF、SPY、VIX）上演示 PCMCI，使用 ParCorr 独立性检验滞后关系，并通过 block-bootstrap 稳定性进行验证，再与成对 Granger 因果进行比较。结果为零结论：没有滞后边能在稳健性阈值以上保持稳定。
- [`08_neural_causal_discovery`](08_neural_causal_discovery.ipynb) — 在相同的七只 ETF 面板上运行 NOTEARS、VAR-LiNGAM（从头实现并通过 causal-learn 运行）、PCMCI 和 Granger 因果，便于在相同数据上直接比较。包括合成 DGP 验证、block-bootstrap 稳定性和效应大小解读，展示各方法可能给出从零到数十条边不等的结果。
- [`09_adia_causal_benchmark`](09_adia_causal_benchmark.ipynb) — 在简化设置下复现 ADIA Lab 因果发现挑战赛（Olivetti 等，2026）：监督分类器根据构造的因果特征学习变量角色，并与 PC 算法基线比较。本 notebook 将监督方法的胜出界定为已知合成机制下的摊销推断，而非可迁移的因果能力。

<a id="157-case-study-causal-evidence"></a>

### 15.7 案例研究中的因果证据

本节汇总九个案例研究中的 DML 估计，对每个主要处理效应分别检查 HAC 显著性和 block-permutation 证伪两项门槛，并展示混杂偏差普遍存在，以及预测能力与因果效应是不同的概念。

- [`10_case_study_insights`](10_case_study_insights.ipynb) — 查询各案例研究的因果 registry，构建跨数据集的 DML 效应森林图及 HAC 置信区间、与朴素 OLS 的混杂偏差比较、HAC 显著性与证伪结果的交叉表，以及多预测期限覆盖情况。这里提供本章面向读者的综合结果；各案例的深入分析见 `case_studies/{cs}/12_causal_dml.py`。

<a id="158-summary"></a>

### 15.8 小结

本节根据假设脆弱程度梳理方法选择，并将因果估计与下游应用连接起来：在投资组合构建（第 17 章）中按因果置信度为因子加权，在风险管理（第 19 章）中确定仓位规模时考虑效应的不确定性。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录运行
uv run python 15_causal_estimation/<notebook>.py

# 测试模式（通过 Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "15_causal_estimation"

# 无界面模式（不显示图形）
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 15_causal_estimation/<notebook>.py
```

> `08_neural_causal_discovery` 全程运行约需 40 分钟（NOTEARS block-bootstrap 加上 PCMCI 条件独立性搜索）。
>
> `06_fed_announcement_bsts` 需要在 `ml4t-py312` Docker 镜像中使用 `/opt/bsts/bin/python`。这一隔离解释器保留了其他 notebook 使用的 NumPy 2 签名栈，同时满足 `tfcausalimpact` 对 NumPy 1 和 pandas 2.2 的要求。

<a id="dependencies"></a>

## 依赖关系

**前置内容**：第 7 章（§7.5）介绍 DAG、结构角色和单特征合理性检查；本章将它们推广到多变量场景。

**后续应用**：第 17 章（投资组合构建）可以根据因果置信度为因子加权；第 19 章（风险管理）可以在确定仓位规模时考虑效应不确定性。

**主要程序库**：`econml`、`dowhy`、`tfcausalimpact`、`tigramite`、`causal-learn`、`lightgbm`，以及提供 HAC 推断和证伪工具的 `ml4t-diagnostic`。

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [因果、混杂与看似有效信号的误导](https://ml4trading.io/primer/causality-confounding-and-why-good-signals-can-be-misleading/)

**进阶**

- [因果 DAG 中的后门调整与控制变量选择](https://ml4trading.io/primer/backdoor-adjustment-and-control-selection-in-causal-dags/)
- [金融市场中的干扰、溢出与 SUTVA 违反](https://ml4trading.io/primer/interference-spillovers-and-sutva-violations-in-financial-markets/)
- [潜在结果与 Rubin 因果模型](https://ml4trading.io/primer/potential-outcomes-and-the-rubin-causal-model/)
- [BSTS 反事实模型实际学习了什么](https://ml4trading.io/primer/what-the-bsts-counterfactual-actually-learns/)

**高级**

- [时间序列的贝叶斯推断与 MCMC](https://ml4trading.io/primer/bayesian-inference-and-mcmc-for-time-series/)
- [观测金融研究中的敏感性分析、安慰剂与负对照](https://ml4trading.io/primer/sensitivity-analysis-placebos-and-negative-controls-in-observational-finance/)
- [正交化为何有效：双重机器学习的机制](https://ml4trading.io/primer/why-orthogonalization-works-the-mechanism-behind-double-machine-learning/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Aapo Hyvärinen et al.** (2010). [Estimation of a Structural Vector Autoregression Model Using Non-Gaussianity](https://www.jmlr.org/papers/v11/hyvarinen10a.html). *Journal of Machine Learning Research*.
- **Alexander Reisach et al.** (2021). [Beware of the Simulated DAG! Causal Discovery Benchmarks May Be Easy to Game](https://proceedings.neurips.cc/paper_files/paper/2021/hash/e987eff4a7c7b7e580d659feb6f60c1a-Abstract.html). *Curran Associates, Inc.*.
- **Alexandre Belloni et al.** (2012). [Inference on Treatment Effects After Selection Amongst High-Dimensional Controls](https://doi.org/10.48550/arXiv.1201.0224).
- **Ali Shojaie and Emily B. Fox** (2022). [Granger Causality: A Review and Recent Advances](https://doi.org/10.1146/annurev-statistics-040120-010930). *Annual Review of Statistics and Its Application*.
- **David H. Bailey and Marcos Lopez de Prado** (2014). [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://doi.org/10.2139/ssrn.2460551).
- **Emanuele Olivetti et al.** (2026). [Can AI Learn Causal Structure? Evidence from ADIA Lab's Causal Discovery Challenge](https://doi.org/10.2139/ssrn.6125566).
- **Guanhao Feng et al.** (2020). [Taming the Factor Zoo: A Test of New Factors](https://doi.org/10.1111/jofi.12883). *The Journal of Finance*.
- **Guido W. Imbens and Joshua D. Angrist** (1994). [Identification and Estimation of Local Average Treatment Effects](https://doi.org/10.2307/2951620). *Econometrica*.
- **Jakob Runge et al.** (2019). [Inferring causation from time series in Earth system sciences](https://doi.org/10.1038/s41467-019-10105-3). *Nature Communications*.
- **Kay H. Brodersen et al.** (2015). [Inferring causal impact using Bayesian structural time-series models](https://doi.org/10.1214/14-AOAS788). *The Annals of Applied Statistics*.
- **Marcos Lopez de Prado** (2022). [Causal Factor Investing: Can Factor Investing Become Scientific?](https://doi.org/10.2139/ssrn.4205613).
- **Peter Spirtes et al.** (2000). Causation, Prediction, and Search.
- **Victor Chernozhukov et al.** (2018). [Double/debiased machine learning for treatment and structural parameters](https://doi.org/10.1111/ectj.12097). *The Econometrics Journal*.
- **Xun Zheng et al.** (2018). [DAGs with NO TEARS: Continuous Optimization for Structure Learning](https://doi.org/10.48550/arXiv.1803.01422).
