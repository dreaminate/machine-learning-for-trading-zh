<a id="chapter-12-gradient-boosting-and-advanced-tabular-models"></a>

# 第 12 章：梯度提升与高级表格模型

本章以单棵决策树为起点，帮助读者理解如何过渡到 GBM。它解释了树模型为何适合金融数据，Random Forests 为何能解决方差问题却无法解决偏差问题，以及 boosting 为何重要：它把逐步纠正误差转变为一条实用路径，让模型学到线性模型容易遗漏的非线性、阈值型结构。

<a id="learning-objectives"></a>

## 学习目标

* 说明 boosting 与 bagging 的区别，以及误差逐步校正为何使 GBM 能有效处理金融表格预测问题
* 根据类别变量结构、计算环境、延迟需求和数据泄漏风险，在 XGBoost、LightGBM 和 CatBoost 之间作出选择
* 为金融任务选择合适的 GBM 目标函数和约束，包括逐点回归、learning to rank 和单调约束
* 使用 Optuna、高效的剪枝、多目标搜索和适用于时间序列的验证方法来调优 GBM
* 使用 TreeSHAP 分析已部署树模型的特征效应、交互、稳定性和漂移
* 评估 TabPFN、TabM 和 TabR 等表格深度学习方法相较 GBM 是否值得考虑
* 解读跨案例研究证据，判断非线性树模型相较线性基线是否值得增加复杂度

<a id="sections"></a>

## 各节内容

<a id="121-from-decision-trees-to-ensembles"></a>

### 12.1 从决策树到集成模型

本节以单棵决策树为起点，帮助读者理解如何过渡到 GBM。它解释了树模型为何适合金融数据，Random Forests 为何能解决方差问题却无法解决偏差问题，以及 boosting 为何重要：它把逐步纠正误差转变为一条实用路径，让模型学到线性模型容易遗漏的非线性、阈值型结构。

- [`01_ensemble_foundations`](01_ensemble_foundations.ipynb) — 在 Chen-Pelger-Zhu 学术公司特征面板上比较 RF 与 XGBoost、LightGBM、CatBoost；量化 GBM 相对 bagging 的优势，以及不同 boosting 库之间的较小差距。_运行时间：约 6 分钟。_

<a id="122-gradient-boosting-machines"></a>

### 12.2 梯度提升模型

这是本章的应用核心。本节介绍各类方法共有的 boosting 框架，解释 GBM 为何适合金融表格数据，以及 XGBoost、LightGBM 和 CatBoost 在正则化、速度、类别变量处理、GPU 行为和部署权衡上的差异。本节还从库之间的比较延伸到从业者实际面临的选择：何时排序比点预测更重要、单调约束何时能提高稳健性，以及为什么模型原生的特征重要性并不足够。

- [`02_gbm_comparison`](02_gbm_comparison.ipynb) — 系统比较 GBM：在 ETF 面板上测试 4 个库 × 3 套预设 × CPU/GPU，此外还包括 500 万行规模测试、learning to rank 和单调约束演示。_运行时间：约 45 分钟；内存峰值：约 52 GB；建议使用 GPU。_

<a id="123-deep-learning-alternatives-for-tabular-data"></a>

### 12.3 表格数据的深度学习替代方法

本节介绍相关研究进展，同时保持本章的实践重点。它指出 GBM 仍是大多数金融表格问题的默认选择，同时展示 TabPFN、TabM 和 TabR 等较新的神经网络方法在哪些情况下值得增加复杂度。这里的价值不是炒作新方法，而是提供一个基于不同情形的决策框架，帮助读者判断在时间分布变化和生产约束下，表格深度学习模型何时能带来额外收益。

- [`03_dl_vs_gbm`](03_dl_vs_gbm.ipynb) — 在 ETF 面板上，以 walk-forward IC、训练时间和提前停止行为比较 LightGBM、TabM、TabPFN 和简化的 torch MLP。建议使用 GPU 训练 TabM。

<a id="124-advanced-hyperparameter-tuning-with-optuna"></a>

### 12.4 使用 Optuna 进行高级超参数调优

本节将调参从临时试错转变为有纪律的优化问题。它说明了贝叶斯搜索为何特别适合 GBM，Optuna 的 TPE 和剪枝机制如何减少无效计算，以及多目标调参和适用于时间序列的调参如何更贴近交易实际。本节将模型质量与验证设计、计算预算以及始终存在的验证集过拟合风险联系起来。

- [`04_optuna_tuning`](04_optuna_tuning.ipynb) — 在 ETF 上使用 LightGBM 的完整 Optuna 超参数优化流程：比较单折与 walk-forward 超参数优化、剪枝和 fANOVA 重要性。_运行时间：约 11 分钟。_
- [`05_cross_library_hpo`](05_cross_library_hpo.ipynb) — 在 Chen-Pelger-Zhu 公司特征数据上，以相同搜索预算对不同 GBM 库（XGBoost、LightGBM、CatBoost）进行超参数优化。_运行时间：约 25 分钟；建议使用 GPU。_
- [`06_optuna_multi_asset`](06_optuna_multi_asset.ipynb) — 使用 Pareto 前沿进行多目标超参数优化（IC 与换手率），并研究在 ETF 和 CME 期货之间迁移超参数。
- [`07_hpo_comparison`](07_hpo_comparison.ipynb) — 在相同预算下比较 Grid Search 与 Optuna TPE，分别使用离散网格和连续搜索空间。_运行时间：约 15 分钟。_

<a id="125-model-explainability-with-shap"></a>

### 12.5 使用 SHAP 解释模型

本节将可解释性定位为模型工作流的一部分，而非事后添加的装饰。它展示 TreeSHAP 如何使树集成模型的依赖关系分析、交互发现和漂移监测成为可行的实践，同时通过讨论解释不稳定性和 Rashomon effect 提醒读者避免过度自信。读者应关注本节，因为它将解释用于特征剪枝、不确定性诊断和生产监测，而不是只绘制静态的特征重要性图表。

- [`08_shap_analysis`](08_shap_analysis.ipynb) — 在 ETF 上进行 TreeSHAP 全局和局部解释、MDI/PFI/SHAP 一致性分析、交互分解、walk-forward 漂移分析，以及基于 SHAP 的特征选择。
- [`09_xai_limitations`](09_xai_limitations.ipynb) — 展示 XAI 的不稳定性：相似的预测可能对应差异很大的 SHAP 解释（Rashomon set），而名义上等价的拟合所得 SHAP 也可能呈现系统差异。
- [`10_shap_nlp_sentiment`](10_shap_nlp_sentiment.ipynb) — 对 FinBERT 情感分类进行基于 SHAP 的 token 级归因；建议使用 GPU 进行 Transformer 推理。
- [`11_conformal_gbm`](11_conformal_gbm.ipynb) — 对 GBM 回归进行 conformal 预测区间分析（split conformal、QR-conformal、CQR），并诊断实测覆盖率。

<a id="126-case-study-insights"></a>

### 12.6 案例研究中的发现

本节呈现本章的实证结果。它不把 GBM 当作抽象的最佳实践，而是展示 GBM 在全书案例研究中的适用情形、线性模型仍占优势的情形、通常有效的损失函数和树规模、预测期限与标签设计为何可能和模型类别同样重要，以及缺少留出集确认时验证结果为何仍不稳健。本章最具体的信息是：非线性模型往往有帮助，但真正的优势通常来自模型、标签、预测期限和评估设计的匹配。

- [`12_case_study_insights`](12_case_study_insights.ipynb) — GBM 系列的跨案例研究分析 notebook：通过 HAC 推断分析按日合并的 IC，比较损失函数/树深/叶节点网格，研究 checkpoint 轨迹的峰值分布、留出集上的表现衰减，以及 Linear/GBM/TabM 三方比较。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录运行
uv run python 12_gradient_boosting/<notebook>.py

# 测试模式（通过 Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "12_gradient_boosting"
```

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [偏差与方差的权衡](https://ml4trading.io/primer/the-bias-variance-tradeoff/)
- [时间序列的滚动前推验证](https://ml4trading.io/primer/walk-forward-validation-for-time-series/)

**进阶**

- [时间依赖下的贝叶斯超参数优化](https://ml4trading.io/primer/bayesian-hyperparameter-optimization-under-temporal-dependence/)
- [金融机器学习中避免泄漏的类别编码](https://ml4trading.io/primer/leakage-safe-categorical-encoding-for-financial-ml/)
- [损失函数、误差指标及其盲点](https://ml4trading.io/primer/loss-functions-error-metrics-and-what-they-hide/)
- [正则化几何：Ridge、LASSO 与 Elastic Net 的工作原理](https://ml4trading.io/primer/regularization-geometry-how-ridge-lasso-and-elastic-net-actually-work/)
- [模型调参中的选择偏差](https://ml4trading.io/primer/selection-bias-in-model-tuning-why-your-best-validation-score-lies/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **David Holzmüller et al.** (2024). [Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data](https://doi.org/10.48550/arXiv.2407.04491).
- **Guolin Ke et al.** (2017). [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). *Curran Associates, Inc.*.
- **Ivan Rubachev et al.** (2024). [TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks](https://arxiv.org/abs/2406.19380).
- **James O'Donovan and Gloria Yang Yu** (2024). [A Transaction Cost Perspective on Option Anomalies](https://doi.org/10.2139/ssrn.4806038).
- **Jerome H. Friedman** (2001). [Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451). *The Annals of Statistics*.
- **Leo Breiman** (2001). Statistical Modeling: The Two Cultures.
- **Leo Breiman** (2001). [Random Forests](https://doi.org/http://dx.doi.org.prx.library.gatech.edu/10.1023/A:1010933404324). *Machine Learning; Dordrecht*.
- **Liudmila Prokhorenkova et al.** (2019). [CatBoost: unbiased boosting with categorical features](http://arxiv.org/abs/1706.09516). *arXiv:1706.09516 [cs]*.
- **Léo Grinsztajn et al.** (2025). [Scaling TabPFN: Sketching and Feature Selection for Tabular Prior-Data Fitted Networks](https://arxiv.org/abs/2501.02945).
- **Nick Erickson et al.** (2020). [AutoGluon-Tabular: Robust and Accurate AutoML for Structured Data](https://arxiv.org/abs/2003.06505).
- **Nick Erickson et al.** (2025). [TabArena: A Living Benchmark for Tabular Prediction](https://arxiv.org/abs/2501.02474).
- **Noah Hollmann et al.** (2025). [Accurate Predictions on Small Data with a Tabular Foundation Model](https://doi.org/10.1038/s41586-024-08328-6). *Nature*.
- **Scott M Lundberg et al.** (2017). [A Unified Approach to Interpreting Model Predictions](http://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions.pdf). *Curran Associates, Inc.*.
- **Scott M. Lundberg et al.** (2020). [From Local Explanations to Global Understanding with Explainable AI for Trees](https://doi.org/10.1038/s42256-019-0138-9). *Nature Machine Intelligence*.
- **Tianqi Chen and Carlos Guestrin** (2016). [XGBoost: A Scalable Tree Boosting System](https://doi.org/10.1145/2939672.2939785). *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining - KDD '16*.
- **Yury Gorishniy et al.** (2024). [TabR: Tabular Deep Learning Meets Nearest Neighbors](https://arxiv.org/abs/2307.14338).
- **Yury Gorishniy et al.** (2025). [TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling](https://arxiv.org/abs/2410.24210).
- **Ziyu Ye et al.** (2024). [TALENT: A Tabular Analytics and Learning Toolkit](https://openreview.net/forum?id=VhiUcSmK4a).
