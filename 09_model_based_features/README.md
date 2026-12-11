<a id="chapter-9-model-based-feature-extraction"></a>

# 第 9 章：基于模型的特征提取

第 8 章通过聚合观测数据和进行确定性变换来构造特征。本章则从**拟合过程**中构造特征：一类是系数、持久性度量和隐状态，另一类是滤波估计、创新项、预测值、条件方差、市场状态概率和后验不确定性。整体方法一致：在训练数据上拟合一个过程，再把它的输出用作特征列。

本章按特征提取方法组织内容，而不是按经济类别组织，因为一个拟合过程可以生成多种特征：Kalman 滤波器可以得到水平、趋势、创新项和不确定性；GARCH 模型可以得到条件波动率和持久性参数；市场状态模型可以得到概率、持续时间和转移结构。所有这些方法都必须满足相同的时点要求：每个估计值、状态、预测值和概率，都必须能仅用其时间戳对应时点已知的信息计算；必须在滚动前推流程内部重新估计；并与其生成的特征一并记录版本。

<a id="learning-objectives"></a>

## 学习目标

* 区分直接特征与基于模型的特征，并判断拟合过程何时能在直接变换之外增加有用信息。
* 使用拟合过程提取预测值、滤波状态、残差、条件波动率、市场状态概率和不确定性摘要，作为下游特征。
* 从诊断、信号变换、波动率模型、不确定性摘要和市场状态模型中，设计紧凑、可解释的基于模型特征集合。
* 通过在训练窗口内拟合和选择模型、使用滤波而非利用未来信息的输出，并让重拟合频率与在线更新符合滚动前推流程，确保时点正确。
* 把资产级时序输出转化为横截面、基准调整后、配对和资产池级特征，用于多资产预测任务。
* 区分适合研究诊断的探索性时间序列方法，以及适合实盘、满足时点要求的可部署特征。
* 主要把不确定性和市场状态输出用作条件特征，并识别何时不应把它们当作独立交易信号。

<a id="sections"></a>

## 章节结构

<a id="91-diagnostics-and-stationarity-features"></a>

### 9.1 诊断与平稳性特征

基于模型的特征往往起步于诊断，而本节中的诊断兼有两种作用：判断序列需要哪种预处理，并生成可供下游使用的特征列，例如把滚动平稳性统计量用作状态指标、把检测到的结构突变日期用作条件变量，以及用持久性估计概括冲击衰减的速度。

- [`01_visual_diagnostics`](01_visual_diagnostics.ipynb)：从绘图、平稳性检验和自相关分析，到把这些统计量的滚动版本作为特征，展示金融序列诊断的完整流程。使用 ETF 和宏观数据。
- [`02_structural_breaks`](02_structural_breaks.ipynb)：通过经典检验和变点搜索识别序列发生市场状态变化的位置，并演示如何把突变日期变为一个特征列。使用 ETF 数据。
- [`03_fractional_differencing`](03_fractional_differencing.ipynb)：使用分数阶差分使序列达到平稳，同时比一阶差分保留更多记忆。使用 ETF 数据。

<a id="92-transforming-signals-to-uncover-hidden-structure"></a>

### 9.2 转换信号以揭示隐藏结构

滚动统计量会舍弃序列中的大部分信息。Kalman 滤波器用于恢复隐状态，谱方法用于识别周期，小波用于提取特定尺度附近的行为，路径签名则用于刻画路径几何。它们各自提供比移动平均更丰富的表示，并且都必须经过因果化处理后才能作为特征。

- [`04_kalman_filter`](04_kalman_filter.ipynb)：把滤波器用作特征提取器，提取水平、趋势、作为意外程度度量的创新项，以及随时间变化的对冲比率。使用 ETF 数据。
- [`05_spectral_features`](05_spectral_features.ipynb)：提取频域特征，包含小波分解、滚动变换和功率谱密度估计。使用 ETF 数据。
- [`06_path_signatures`](06_path_signatures.ipynb)：把路径签名作为一组特征，并解释其中各项能提供哪些矩信息无法给出的内容。需要 `ml4t-py312` 镜像，见下方运行说明。使用 ETF 数据。

<a id="93-volatility-features"></a>

### 9.3 波动率特征

波动率是这个问题中最容易预测的部分，本节将这种可预测性转化为特征列。ARIMA 残差和预测区间、GARCH 系列的条件方差和持久性、HAR 的各期限权重，以及粗糙度指数，分别概括了持久性、非对称性或期限结构。

- [`07_arima_features`](07_arima_features.ipynb)：把 ARIMA 用作特征提取器而不是预测器，提取其残差、预测值和区间宽度。使用 ETF 数据。
- [`08_garch_volatility`](08_garch_volatility.ipynb)：提取条件波动率、持久性参数，以及上涨与下跌之间的非对称性。使用 ETF 数据。
- [`09_har_rough_volatility`](09_har_rough_volatility.ipynb)：在一个线性模型中刻画三个期限的波动率，介绍模型使用的区间估计量以及粗糙度指数。使用 ETF 和 Nasdaq-100 分钟数据。

<a id="94-uncertainty-features"></a>

### 9.4 不确定性特征

模型的不确定性本身也包含信息。当点预测相同时，后验分布宽度、预测标准误和区间宽度仍可区分识别充分和识别较弱的估计，仓位大小应据此决定。

- [`10_uncertainty_features`](10_uncertainty_features.ipynb)：前向重拟合随机波动率模型，检查采样器诊断以判断其后验结果是否可信，并将预测区间作为一列特征。使用 ETF 数据。

<a id="95-regime-features"></a>

### 9.5 市场状态特征

可以通过透明的阈值规则、隐马尔可夫模型或对完整分布聚类，将变化的市场环境编码为特征。关键在于，市场状态信息更适合用作软条件，而不是在不同模型之间硬切换；因为恰恰在最需要市场状态判断的时候，该判断最不确定。

- [`11_hmm_regimes`](11_hmm_regimes.ipynb)：从基础原理推导市场状态，比较滤波结果与平滑结果，并与两个不需要参数估计的规则作比较。使用 ETF 和宏观数据。
- [`12_wasserstein_regimes`](12_wasserstein_regimes.ipynb)：把每个窗口看作一个分布，依照 Horvath 等人（2021）的方法，使用 Wasserstein 距离进行聚类，并与相同窗口的双矩概括作比较。使用 S&P 500 指数数据。
- [`13_regime_as_feature`](13_regime_as_feature.ipynb)：将市场状态概率作为特征列，与每个状态单独训练一个模型进行比较；市场状态模型在每个 fold 内重新拟合。使用 ETF 和宏观数据。

<a id="96-cross-sectional-and-panel-features"></a>

### 9.6 横截面与面板特征

对公用事业公司和生物科技公司来说，同一季度的条件波动率含义不同。时序特征根据每项资产自身的历史逐一计算；在资产池内排序、相对基准衡量、配对或聚合后，这些特征会更有用。

- [`14_panel_features`](14_panel_features.ipynb)：在一个资产对上计算协整关系和滤波后的对冲比率，再从面板中计算横截面排名、相对基准特征和资产池聚合特征。使用 ETF 数据。

<a id="97-summary"></a>

### 9.7 本章小结

- [`case_study_temporal_summary`](case_study_temporal_summary.ipynb)：查看九个案例研究的基于模型特征阶段写入的内容，读取其产物 schema，并说明 schema 无法揭示哪些信息。使用案例研究产物。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 09_model_based_features/<notebook>.py

# 测试模式（Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "09_model_based_features"
```

> 工作站实测运行时间：`10_uncertainty_features` 约三分钟，耗时主要在采样器；本章其他 Notebook 均在 40 秒内完成。
>
> `06_path_signatures` 需要 `ml4t-py312` Docker 镜像，因为 `esig` 没有适用于 Python 3.14 的 wheel：
>
> ```bash
> docker compose --profile py312 run --rm py312 \
>     python 09_model_based_features/06_path_signatures.py
> ```

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [ACF 与 PACF 的解读](https://ml4trading.io/primer/acf-and-pacf-interpretation/)
- [贝叶斯定理与后验分布](https://ml4trading.io/primer/bayes-theorem-and-posterior-distributions/)
- [假设检验与 p 值](https://ml4trading.io/primer/hypothesis-testing-and-p-values/)
- [马尔可夫链与马尔可夫性](https://ml4trading.io/primer/markov-chains-and-the-markov-property/)
- [历史时点数据与决策时点正确性](https://ml4trading.io/primer/point-in-time-data-and-decision-time-correctness/)
- [平稳性与单位根](https://ml4trading.io/primer/stationarity-and-unit-roots/)
- [用于模拟和验证的金融时间序列典型事实](https://ml4trading.io/primer/stylized-facts-of-financial-time-series-for-simulation-and-validation/)
- [已实现波动率、隐含波动率与波动聚集](https://ml4trading.io/primer/volatility-realized-implied-and-why-it-clusters/)
- [时间序列的滚动前推验证](https://ml4trading.io/primer/walk-forward-validation-for-time-series/)

**进阶**

- [用于特征工程的自回归、移动平均与 ARIMA 基础](https://ml4trading.io/primer/autoregressive-moving-average-and-arima-foundations-for-feature-engineering/)
- [相关数据的区块 bootstrap 与置换检验](https://ml4trading.io/primer/block-bootstrap-and-permutation-testing-for-dependent-data/)
- [相关金融时间序列的 bootstrap 方法](https://ml4trading.io/primer/bootstrap-methods-for-dependent-financial-time-series/)
- [协整](https://ml4trading.io/primer/cointegration/)
- [傅里叶变换基础](https://ml4trading.io/primer/fourier-transform-foundations/)
- [HAC 标准误与稳健推断](https://ml4trading.io/primer/hac-standard-errors-and-robust-inference/)
- [微观结构噪声与买卖价反弹](https://ml4trading.io/primer/microstructure-noise-and-bid-ask-bounce/)
- [基于 OHLC 区间的波动率估计](https://ml4trading.io/primer/range-based-volatility-estimators-from-ohlc-data/)
- [从 Kalman 直觉到 Mamba 的状态空间模型](https://ml4trading.io/primer/state-space-models-from-kalman-intuition-to-mamba/)
- [平稳性检验：ADF、KPSS 与滚动稳定性信号](https://ml4trading.io/primer/stationarity-tests-adf-kpss-and-rolling-stability-signals/)
- [结构突变诊断与距突变时间特征](https://ml4trading.io/primer/structural-break-diagnostics-and-time-since-break-features/)
- [风险控制中的波动率预测机制](https://ml4trading.io/primer/volatility-forecasting-mechanics-for-risk-control/)
- [作为特征提取器的 GARCH、EGARCH 与 HAR 波动率模型](https://ml4trading.io/primer/volatility-models-as-feature-extractors-garch-egarch-and-har/)

**高级**

- [时间序列的贝叶斯推断与 MCMC](https://ml4trading.io/primer/bayesian-inference-and-mcmc-for-time-series/)
- [分数阶差分：保留记忆并去除单位根](https://ml4trading.io/primer/fractional-differencing-keeping-memory-without-keeping-the-unit-root/)
- [金融序列的路径签名与对数签名](https://ml4trading.io/primer/path-signatures-and-log-signatures-for-financial-sequences/)
- [用于特征工程的状态模型：HMM、马尔可夫转换与分布聚类](https://ml4trading.io/primer/regime-models-for-feature-engineering-hmms-markov-switching-and-distributional-clustering/)
- [用于特征工程的状态空间模型与 Kalman 滤波](https://ml4trading.io/primer/state-space-models-and-kalman-filtering-for-feature-engineering/)
- [将不确定性作为特征](https://ml4trading.io/primer/uncertainty-as-a-feature/)
- [多尺度诊断与因果特征设计中的小波](https://ml4trading.io/primer/wavelets-for-multi-scale-diagnostics-and-causal-feature-design/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- (2025). [rlabbe/Kalman-and-Bayesian-Filters-in-Python](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python).
- **Alan Moreira and Tyler Muir** (2017). [Volatility-Managed Portfolios](https://doi.org/10.1111/jofi.12513). *The Journal of Finance*.
- **Andrew Ang and Allan Timmermann** (2011). [Regime Changes and Financial Markets](https://doi.org/10.2139/ssrn.1919497).
- **Andrew Ang and Geert Bekaert** (2002). [International Asset Allocation With Regime Shifts](https://doi.org/10.1093/rfs/15.4.1137). *Review of Financial Studies*.
- **A. Sinem Uysal and John M. Mulvey** (2021). [A Machine Learning Approach in Regime-Switching Risk Parity Portfolios](https://doi.org/10.3905/jfds.2021.1.057). *The Journal of Financial Data Science*.
- **Blanka Horvath et al.** (2021). [Clustering Market Regimes Using the Wasserstein Distance](https://doi.org/10.2139/ssrn.3947905).
- **Daniel B. Nelson** (1991). [Conditional Heteroskedasticity in Asset Returns: A New Approach](https://doi.org/10.2307/2938260). *Econometrica*.
- **David A. Dickey and Wayne A. Fuller** (1979). [Distribution of the Estimators for Autoregressive Time Series with a Unit Root](https://doi.org/10.1080/01621459.1979.10482531). *Journal of the American Statistical Association*.
- **Dennis Yang and Qiang Zhang** (2000). [Drift‐Independent Volatility Estimation Based on High, Low, Open, and Close Prices](https://doi.org/10.1086/209650). *The Journal of Business*.
- **Eric Zivot and Donald W. K. Andrews** (1992). [Further Evidence on the Great Crash, the Oil-Price Shock, and the Unit-Root Hypothesis](https://doi.org/10.2307/1391541). *Journal of Business & Economic Statistics*.
- **Fulvio Corsi** (2009). [A Simple Approximate Long-Memory Model of Realized Volatility](https://doi.org/10.1093/jjfinec/nbp001). *Journal of Financial Econometrics*.
- **Ilya Chevyrev et al.** (2026). [A Primer on the Signature Method in Machine Learning](https://doi.org/10.1007/978-3-031-97239-3_1). *Springer Nature Switzerland*.
- **James D. Hamilton** (1989). [A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle](https://doi.org/10.2307/1912559). *Econometrica*.
- **Jim Gatheral et al.** (2014). [Volatility is rough](https://doi.org/10.48550/arXiv.1410.3394).
- **Jushan Bai and Pierre Perron** (1998). [Estimating and Testing Linear Models with Multiple Structural Changes](https://doi.org/10.2307/2998540). *Econometrica*.
- **Lawrence R. Glosten et al.** (1993). [On the Relation between the Expected Value and the Volatility of the Nominal Excess Return on Stocks](https://EconPapers.repec.org/RePEc:bla:jfinan:v:48:y:1993:i:5:p:1779-1801). *Journal of Finance*.
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.
- **Mark B. Garman and Michael J. Klass** (1980). [On the Estimation of Security Price Volatilities from Historical Data](https://www.jstor.org/stable/2352358). *The Journal of Business*.
- **Matthew D. Hoffman and Andrew Gelman** (2011). [The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo](http://arxiv.org/abs/1111.4246). *arXiv:1111.4246 [cs, stat]*.
- **Michael Betancourt** (2018). [A Conceptual Introduction to Hamiltonian Monte Carlo](http://arxiv.org/abs/1701.02434). *arXiv:1701.02434 [stat]*.
- **Michael Parkinson** (1980). [The Extreme Value Method for Estimating the Variance of the Rate of Return](https://doi.org/10.1086/296071). *The Journal of Business*.
- **R. E. Kalman** (1960). [A New Approach to Linear Filtering and Prediction Problems](https://doi.org/10.1115/1.3662552). *Journal of Basic Engineering*.
- **Robert F. Engle** (1983). [Estimates of the Variance of U. S. Inflation Based upon the ARCH Model](https://doi.org/10.2307/1992480). *Journal of Money, Credit and Banking*.
- **Robert F. Engle and C. W. J. Granger** (1987). [Co-Integration and Error Correction: Representation, Estimation, and Testing](https://doi.org/10.2307/1913236). *Econometrica*.
- **Rob Hyndman** [Forecasting: Principles and Practice](https://Otexts.com/fpp2/).
- **Sophia Sun and Rose Yu** (2025). [Conformal Prediction for Time-series Forecasting with Change Points](https://doi.org/10.48550/arXiv.2509.02844).
- **Søren Johansen and Katarina Juselius** (1990). [Maximum Likelihood Estimation and Inference on Cointegration — with Applications to the Demand for Money](https://doi.org/10.1111/j.1468-0084.1990.mp52002003.x). *Oxford Bulletin of Economics and Statistics*.
- **Stephen J Taylor and Neil Shephard** (2005). [Financial Returns Modelled by the Product of Two Stochastic Processes—A Study of Daily Sugar Prices, 1961–79](https://doi.org/10.1093/oso/9780199257195.003.0003). *Oxford University Press*.
- **Stephen Marra** (2023). [Time-Series Techniques: Estimating Volatility](https://doi.org/10.3905/jpm.2023.1.475). *The Journal of Portfolio Management*.
- **Tim Bollerslev** (1986). [Generalized autoregressive conditional heteroskedasticity](https://doi.org/10.1016/0304-4076(86)90063-1). *Journal of Econometrics*.
- **Yizhan Shu and John M. Mulvey** (2025). [Dynamic Factor Allocation Leveraging Regime-Switching Signals](https://doi.org/10.3905/jpm.2024.1.649). *The Journal of Portfolio Management*.
