<a id="chapter-11-the-ml-pipeline"></a>

# 第 11 章：机器学习管道

本章解释了为什么讨论重点要从经典计量经济学问题转向预测建模。它指出，在交易中，与无偏地恢复参数相比，稳定的样本外预测往往更重要；当特征数量众多、彼此相关且噪声较大时，这一点尤其明显。对读者而言，这说明了一个实际问题：如果目标是生成信号，而不是推断系数，那么收缩方法通常比普通 OLS 更合适。

<a id="learning-objectives"></a>

## 学习目标

- 根据预测结果如何转化为交易决策，在回归和分类任务设定之间作出选择
- 使用时点一致的预处理和标准化，拟合不会发生数据泄漏的正则化线性模型，包括 Ridge、LASSO、Elastic Net 和逻辑回归
- 通过 walk-forward 验证、时间缓冲区，以及必要时的嵌套交叉验证来调优和评估线性模型，以减少选择偏差
- 使用基于 SHAP 的诊断解释模型行为，评估特征重要性、经济合理性和多次重新拟合后的稳定性
- 构建并评估 conformal 预测区间或预测集合，并监测在非平稳市场条件下覆盖率的退化情况
- 运用跨案例研究的证据，判断线性模型何时能作为有力基准，以及何时较弱的线性信号需要更灵活的模型

<a id="sections"></a>

## 各节内容

<a id="111-from-inference-to-prediction"></a>

### 11.1 从推断到预测

本节解释了为什么讨论重点要从经典计量经济学问题转向预测建模。它指出，在交易中，与无偏地恢复参数相比，稳定的样本外预测往往更重要；当特征数量众多、彼此相关且噪声较大时，这一点尤其明显。对读者而言，这说明了一个实际问题：如果目标是生成信号，而不是推断系数，那么收缩方法通常比普通 OLS 更合适。

- [`01_ols_inference`](01_ols_inference.ipynb) — 本 notebook 展示经典推断的做法，为后续转向预测建模作铺垫。我们使用与第 11 章其他部分相同的 ETF 特征和标签拟合 statsmodels OLS 模型，并逐步介绍完整的推断工具：系数显著性、Gauss-Markov 诊断和稳健标准误。

<a id="112-regularized-regression"></a>

### 11.2 正则化回归

这是本章的技术核心。本节介绍 Ridge、LASSO 和 Elastic Net，说明它们如何分别表达信号分散或稀疏的假设，并将这些选择与实际部署流程联系起来：防止数据泄漏的标准化、超参数调优、嵌套验证、替代损失函数、样本加权，以及使用 IC、误差指标和换手率进行评估。读者应关注本节，因为它把“线性基线”从教科书概念变成了一套能够用于实际交易研究的完整流程。

- [`02_regularization_paths`](02_regularization_paths.ipynb) — 本 notebook 比较 OLS、Ridge（L2）、LASSO（L1）和 Elastic Net 回归对 100 只 ETF 的 21 日前瞻收益进行预测的效果。所有模型共用 setup.yaml 中的 8 折 walk-forward 交叉验证，确保比较口径一致。
- [`04_nested_cv_hpo`](04_nested_cv_hpo.ipynb) — 本 notebook 系统介绍超参数选择：先扫描 alpha 网格，描绘正则化空间；再通过 Optuna 比较单层循环和嵌套交叉验证，量化单层循环对性能估计的抬高幅度。

<a id="113-predicting-direction-with-logistic-regression"></a>

### 11.3 使用逻辑回归预测方向

本节将基线任务从连续收益预测扩展到方向预测和类别预测。它说明了分类在什么情况下更适合作为任务设定、如何把预测概率转成仓位，以及当模型输出从收益预测变成概率后，校准、类别不平衡和换手率为何重要。其实用价值在于提高选择的灵活性：合适的预测任务取决于如何将预测结果转化为交易。

- [`03_logistic_classification`](03_logistic_classification.ipynb) — 本 notebook 使用逻辑回归预测 21 日前瞻收益的方向（上涨或下跌），并沿用 02_regularization_paths 中的 ETF 特征和 walk-forward 折。多数交易决策最终可简化为做多、做空或空仓，因此方向预测通常比幅度预测更易处理。

<a id="114-interpreting-models-with-shap"></a>

### 11.4 使用 SHAP 解释模型

本节指出，可解释性是模型验证的一部分，而不是装饰性的附加项。我们使用 SHAP 将预测结果关联回特征，从而检验模型是否学到了符合经济逻辑的关系、这些关系在不同折之间是否稳定，以及模型对高置信度预测的错误是否暴露出特征或模型问题。读者应关注本节，因为它提供了一套有纪律的方法，帮助区分真实信号与看似合理的过拟合。

- [`05_shap_analysis`](05_shap_analysis.ipynb) — 本 notebook 使用 SHAP（SHapley Additive exPlanations）解释一个以第 8 章真实 ETF 特征训练的 Ridge 回归模型。对于线性模型，SHAP 值可精确分解为 $\phi_j = \beta_j \cdot (x_j - \bar{x}_j)$，因此归因过程透明且可验证。

<a id="115-quantifying-predictive-uncertainty"></a>

### 11.5 量化预测不确定性

本节通过 conformal prediction 引入不确定性估计，包括 split-conformal、adaptive conformal inference 和 conformalized quantile regression。这些方法的意义不只在统计层面：它们把区间质量直接关联到仓位规模和风险配置，同时也坦诚说明金融数据不满足可交换性，因此需要监测覆盖效果，不能盲信名义保证。读者应关注本节，因为原始预测在这里转化成了考虑风险的预测结果。

- [`06_conformal_prediction`](06_conformal_prediction.ipynb) — 本 notebook 演示如何使用 conformal prediction 方法生成具有统计覆盖保证的预测区间。传统置信区间假设残差服从高斯分布，而 conformal prediction 只需较少假设（可交换性），便可获得有限样本下有效的区间。
  
<a id="116-case-study-insights"></a>

### 11.6 案例研究中的发现

本节把讨论从方法介绍拓展到实证判断。它展示线性模型在哪些场景表现良好、在哪些场景仅有边际价值、又在哪些场景大体失效；同时强调标签敏感性、预测期限效应、Ridge 的相对优势，以及纳入换手率后 IC 与净交易价值之间的差距。读者应关注本节，因为它确立了后续模型章节必须超越的基线，并说明只有在线性基准确实留下可改进空间时，增加模型复杂度才有理由。

- [`07_case_study_insights`](07_case_study_insights.ipynb) — 本 notebook 比较全部 9 个案例研究中的线性模型结果，考察正则化线性模型在不同资产类别、频率和预测期限下何时成功、何时失效，以及原因是什么。使用 classification_metrics、coefficients 和 model_ic 数据。
- [`08_ml_backtest_intro`](08_ml_backtest_intro.ipynb) — 本 notebook 用一个教学回测，将 etfs 案例中的机器学习信号与简单动量基线进行比较。它说明正 IC 不保证投资组合盈利，因为换手率和交易成本可能会侵蚀预测优势。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录运行
uv run python 11_ml_pipeline/<notebook>.py

# 测试模式（通过 Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "11_ml_pipeline"
```

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [假设检验与 p 值](https://ml4trading.io/primer/hypothesis-testing-and-p-values/)
- [偏差与方差的权衡](https://ml4trading.io/primer/the-bias-variance-tradeoff/)
- [时间序列的滚动前推验证](https://ml4trading.io/primer/walk-forward-validation-for-time-series/)

**进阶**

- [时间依赖下的贝叶斯超参数优化](https://ml4trading.io/primer/bayesian-hyperparameter-optimization-under-temporal-dependence/)
- [用线性模型理解经典统计检验](https://ml4trading.io/primer/classical-statistical-tests-as-linear-models/)
- [估计误差与 Markowitz 诅咒](https://ml4trading.io/primer/estimation-error-and-the-markowitz-curse/)
- [标签重叠：有效样本为何少于表面数量](https://ml4trading.io/primer/label-overlap-why-your-sample-is-smaller-than-you-think/)
- [损失函数、误差指标及其盲点](https://ml4trading.io/primer/loss-functions-error-metrics-and-what-they-hide/)
- [恰当评分规则](https://ml4trading.io/primer/proper-scoring-rules/)
- [金融事件预测的恰当评分规则](https://ml4trading.io/primer/proper-scoring-rules-for-financial-event-forecasts/)
- [正则化几何：Ridge、LASSO 与 Elastic Net 的工作原理](https://ml4trading.io/primer/regularization-geometry-how-ridge-lasso-and-elastic-net-actually-work/)
- [模型调参中的选择偏差](https://ml4trading.io/primer/selection-bias-in-model-tuning-why-your-best-validation-score-lies/)
- [深度时间序列模型的不确定性估计与校准](https://ml4trading.io/primer/uncertainty-estimation-and-calibration-for-deep-time-series-models/)

**高级**

- [金融 conformal 预测的覆盖率、可交换性与漂移](https://ml4trading.io/primer/conformal-prediction-in-finance-coverage-exchangeability-and-drift/)
- [将不确定性作为特征](https://ml4trading.io/primer/uncertainty-as-a-feature/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Alexandru Niculescu-Mizil and Rich Caruana** (2005). [Predicting good probabilities with supervised learning](https://doi.org/10.1145/1102351.1102430). *Association for Computing Machinery*.
- **Anastasios N. Angelopoulos and Stephen Bates** ( 2022). [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](http://arxiv.org/abs/2107.07511).
- **Gavin C Cawley and Nicola L C Talbot** (2010). On Over-ﬁtting in Model Selection and Subsequent Selection Bias in Performance Evaluation.
- **Harold William Kuhn et al.** (1953). [17. A Value for n-Person Games](https://doi.org/10.1515/9781400881970-018). *Princeton University Press*.
- **Harris Papadopoulos et al.** (2002). [Inductive confidence machines for regression](https://doi.org/10.1007/3-540-36755-1_29). *Springer-Verlag*.
- **Hui Zou and Trevor Hastie** ( 2005). [Regularization and Variable Selection Via the Elastic Net](https://doi.org/10.1111/j.1467-9868.2005.00503.x). *Journal of the Royal Statistical Society Series B: Statistical Methodology*.
- **I. Elizabeth Kumar et al.** ( 2020). [Problems with Shapley-value-based explanations as feature importance measures](https://doi.org/10.48550/arXiv.2002.11097).
- **Isaac Gibbs and Emmanuel Candès** (2023). [Conformal Inference for Online Prediction with Arbitrary Distribution Shifts](https://doi.org/10.48550/arXiv.2208.08401).
- **Isaac Gibbs and Emmanuel Candès** (2021). [Adaptive Conformal Inference Under Distribution Shift](https://doi.org/10.48550/arXiv.2106.00170).
- **James O'Donovan and Gloria Yang Yu** (2024). [A Transaction Cost Perspective on Option Anomalies](https://doi.org/10.2139/ssrn.4806038).
- **Jing Lei et al.** (2017). [Distribution-Free Predictive Inference For Regression](https://doi.org/10.48550/arXiv.1604.04173).
- **Joseph Simonian** ( 2024). [Using Econometrics vs. Machine Learning: What, When, and How](https://doi.org/10.3905/jpm.2024.1.623). *The Journal of Portfolio Management*.
- **Kjersti Aas et al.** (2021). [Explaining individual predictions when features are dependent: More accurate approximations to Shapley values](https://doi.org/10.1016/j.artint.2021.103502). *Artificial Intelligence*.
- **Leo Breiman** (2001). Statistical Modeling: The Two Cultures.
- **Peter J. Huber** (1964). [Robust Estimation of a Location Parameter](https://doi.org/10.1214/aoms/1177703732). *The Annals of Mathematical Statistics*.
- [Regression Shrinkage and Selection via the Lasso on JSTOR](https://www.jstor.org/stable/2346178?if_data=e30%3D&seq=1).
- **Rina Foygel Barber et al.** ( 2023). [Conformal prediction beyond exchangeability](https://doi.org/10.1214/23-AOS2276). *The Annals of Statistics*.
- **Robert Tibshirani** (1996). [Regression Shrinkage and Selection Via the Lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x). *Journal of the Royal Statistical Society: Series B (Methodological)*.
- **Ryan J. Tibshirani et al.** ( 2020). [Conformal Prediction Under Covariate Shift](https://doi.org/10.48550/arXiv.1904.06019).
- **Scott M Lundberg et al.** ( 2017). [A Unified Approach to Interpreting Model Predictions](http://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions.pdf). *Curran Associates, Inc.*.
- **Shihao Gu et al.** (2020). [Empirical Asset Pricing via Machine Learning](https://doi.org/10.1093/rfs/hhaa009). *The Review of Financial Studies*.
- **Sophia Sun and Rose Yu** ( 2025). [Conformal Prediction for Time-series Forecasting with Change Points](https://doi.org/10.48550/arXiv.2509.02844).
- **Sophia Sun and Rose Yu** (2024). [Copula Conformal Prediction for Multi-step Time Series Forecasting](https://doi.org/10.48550/arXiv.2212.03281).
- **Takuya Akiba et al.** (2019). [Optuna: A Next-generation Hyperparameter Optimization Framework](https://doi.org/10.48550/arXiv.1907.10902).
- **Trevor Hastie et al.** (2009). [The Elements of Statistical Learning: Data Mining, Inference, and Prediction, Second Edition](https://doi.org/10.1007/978-0-387-84858-7). *Springer-Verlag*.
- **Yaniv Romano et al.** (2019). [Conformalized Quantile Regression](https://doi.org/10.48550/arXiv.1905.03222).
