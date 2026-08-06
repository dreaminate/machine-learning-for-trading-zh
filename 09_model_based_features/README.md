# 第 9 章：基于模型的特征提取

本章不再只把 diagnostics 视为预处理检查。平稳性检验、断点诊断和分数阶差分本身也可以成为特征生成器，使 persistence、structural instability 和 memory preservation 从建模前的一次性门禁，转化为下游模型的输入。许多金融序列只有在明确它们属于何种时间对象、以及多大程度的变换有依据之后，才真正适合使用。

<p align="center">
  <img src="../assets/chapter_figures/figure_9_3_hmm_architecture.jpeg" width="760" alt="隐马尔可夫模型的 Regime 架构">
</p>

<p align="center"><em>Regime 模型把潜在市场状态转化为 filtered probabilities，并可在不看未来的前提下作为特征使用。</em></p>

## 学习目标

* 区分直接特征与基于模型的特征，并判断拟合过程何时能在直接变换之外增加有用信息。
* 使用拟合过程提取 forecasts、filtered states、residuals、conditional volatility、regime probabilities 和 uncertainty summaries，作为下游特征。
* 从 diagnostics、signal transforms、volatility models、uncertainty summaries 和 regime models 中设计紧凑、可解释的 model-based feature set。
* 通过在训练窗口内拟合和选择模型、使用 filtered 而非 future-informed outputs，并让 refit cadence 与 online updates 对齐 walk-forward protocol，强制 point-in-time 正确性。
* 把资产级时间输出转化为 cross-sectional、benchmark-adjusted、pairwise 和 universe-level features，用于多资产预测任务。
* 区分适合研究诊断的探索性时间序列方法，和适合实盘 point-in-time 使用的可部署特征。
* 主要把 uncertainty 和 regime outputs 用作 conditioning features，并识别何时不应把它们当作独立交易信号。

## 章节结构

### 9.1 Diagnostics 与平稳性特征

本节不再只把 diagnostics 视为预处理检查。平稳性检验、break diagnostics 和 fractional differencing 本身也可以成为特征生成器，使 persistence、structural instability 和 memory preservation 从建模前的一次性门禁，转化为下游模型的输入。许多金融序列只有在明确它们属于何种时间对象、以及多大程度的变换有依据之后，才真正适合使用。

- [`01_visual_diagnostics`](01_visual_diagnostics.ipynb)：演示金融时间序列完整诊断工作流：视觉检查、平稳性检验、自相关分析和 rolling diagnostic features。使用 `etfs`、`macro` 数据。
- [`02_structural_breaks`](02_structural_breaks.ipynb)：演示检测金融时间序列结构断点的经典方法和 ML 方法。使用 `etfs` 数据。
- [`03_fractional_differencing`](03_fractional_differencing.ipynb)：演示 fractional differentiation (FFD)，该技术在实现平稳性的同时尽量保留记忆。使用 `etf_data`、`etfs` 数据。

### 9.2 转换信号以揭示隐藏结构

本节说明，rolling statistics 对严肃的时间特征工程往往会丢失过多信息。Kalman filter、spectral method、wavelet 和 path signature 分别恢复顺序结构中的不同隐藏方面：latent state、cycle、scale-localized behavior 和 path geometry。内容从常见的移动平均与 rolling volatility 扩展到更丰富的时间序列表征，同时仍把因果部署约束纳入考虑。

- [`04_kalman_filter`](04_kalman_filter.ipynb)：把 Kalman filter 作为生产特征提取器演示：level estimation、trend detection、innovation（surprise）signals 和 dynamic hedge ratio estimation。使用 `etfs` 数据。
- [`05_spectral_features`](05_spectral_features.ipynb)：演示频域特征工程：用于多分辨率分析的 wavelet decomposition、用于生产 spectral features 的 rolling FFT，以及用于稳健 power spectral density 估计的 Welch's method。使用 `etfs` 数据。
- [`06_path_signatures`](06_path_signatures.ipynb)：需要 Docker；该 notebook 使用 esig，这是 x86-only 包，不包含在默认环境中。运行方式：`docker compose --profile py312 run --rm py312 python 09_model_based_features/06_path_signatures.py`。使用 `etfs` 数据。

### 9.3 波动率特征

本节把波动率视为问题中最可预测的部分，并说明拟合模型如何把这种可预测性转化为可用特征。ARIMA residual、GARCH-family output、HAR coefficient 和 roughness measure 不再只是孤立的计量经济学产物，而是对 persistence、asymmetry 和 horizon structure 的概括。这些特征可用于预测，也可用于对风险敏感的下游决策。

- [`07_arima_features`](07_arima_features.ipynb)：把 ARIMA 作为特征提取器而非独立预测器演示。关键输出包括 residuals、forecast values 和 forecast uncertainty，并进入下游 ML 流水线。
- [`08_garch_volatility`](08_garch_volatility.ipynb)：从 GARCH family models 中提取波动率特征：conditional volatility、persistence parameters 和 leverage effects。使用 `etfs`、`symbol_returns` 数据。
- [`09_har_rough_volatility`](09_har_rough_volatility.ipynb)：覆盖多 horizon 波动率建模，以及作为 ML 交易系统特征的 Hurst exponent。使用 `etfs` 数据。

### 9.4 不确定性特征

本节提出一个重要概念：模型的不确定性本身也包含信息。即使点预测相同，posterior width、forecast standard error 和 interval width 仍能区分有力估计与识别较弱的估计。在交易中，信号强度、仓位规模和解释不仅应取决于模型预测什么，还应取决于模型有多大把握。

- [`10_uncertainty_features`](10_uncertainty_features.ipynb)：演示贝叶斯和频率学派的不确定性特征提取方法。Posterior distributions 和 prediction intervals 不只是 diagnostics，也会成为 ML 输入。使用 `etfs` 数据。

### 9.5 Regime 特征

本节说明如何把变化的市场环境编码为特征，方法从透明的阈值规则延伸到 HMM、Markov-switching model 和基于分布的聚类。最重要的结论是，regime 信息通常更适合作为 soft conditioning input，而不是在多个独立模型之间进行脆弱的 hard switch。状态意识经常会改变其他信号的解释，尤其是在转折和压力阶段附近。

- [`11_hmm_regimes`](11_hmm_regimes.ipynb)：从一阶原理到生产考虑，系统介绍金融 regime detection 中的 HMM。使用 `etfs`、`macro` 数据。
- [`12_wasserstein_regimes`](12_wasserstein_regimes.ipynb)：实现 Horvath et al. (2021) 的 "Clustering Market Regimes Using the Wasserstein Distance" 方法。它不对 moment features（mean、variance、skewness）聚类，而是把每个时间窗口视为经验分布，并使用 optimal transport 聚类。
- [`13_regime_as_feature`](13_regime_as_feature.ipynb)：演示 regime-as-feature 方法：使用 regime probabilities 作为 ML 模型输入特征，而不是根据检测到的 regime 在专门模型之间切换。使用 `etfs`、`macro` 数据。

### 9.6 横截面与面板特征

本节把逐资产时间建模连接到全书后续使用的多资产工作流。原始时间输出经过 universe 内排序、benchmark adjustment、pairwise state 转换或市场层聚合后，会更有用途。基于模型的特征工程由此从单序列练习转化为可用于真实横截面预测和投资组合构建的方法。

- [`14_panel_features`](14_panel_features.ipynb)：演示 panel-level temporal features：pairwise relationships（cointegration、Kalman hedge ratios、O-U half-life）和 cross-sectional transforms（ranking、relative features、universe aggregation）。使用 `etfs` 数据。

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 09_model_based_features/<notebook>.py

# 测试模式（通过 Papermill 使用缩减数据）
uv run pytest tests/test_notebooks.py -v -k "09_model_based_features"
```

> Runtime：`07_arima_features` 约 1-2 分钟，`10_uncertainty_features` 约 3 分钟（PyMC NUTS sampling）；其余 notebook 在笔记本电脑上均少于 40 秒。
>
> `06_path_signatures` 需要 `ml4t-py312` Docker 镜像（`esig` 库是 x86-only，默认环境中没有）：
>
> ```bash
> docker compose --profile py312 run --rm py312 \
>     python 09_model_based_features/06_path_signatures.py
> ```

## 参考文献

- **Andrew Ang and Geert Bekaert** (2002). [International Asset Allocation With Regime Shifts](https://doi.org/10.1093/rfs/15.4.1137). *Review of Financial Studies*.
- **Andrew Ang and Allan Timmermann** (2011). [Regime Changes and Financial Markets](https://doi.org/10.2139/ssrn.1919497).
- **Michael Betancourt** (2018). [A Conceptual Introduction to Hamiltonian Monte Carlo](http://arxiv.org/abs/1701.02434). *arXiv:1701.02434 [stat]*.
- **Tim Bollerslev** (1986). [Generalized autoregressive conditional heteroskedasticity](https://doi.org/10.1016/0304-4076(86)90063-1). *Journal of Econometrics*.
- **Ilya Chevyrev et al.** (2026). [A Primer on the Signature Method in Machine Learning](https://doi.org/10.1007/978-3-031-97239-3_1). *Springer Nature Switzerland*.
- **Fulvio Corsi** (2009). [A Simple Approximate Long-Memory Model of Realized Volatility](https://doi.org/10.1093/jjfinec/nbp001). *Journal of Financial Econometrics*.
- **Robert F. Engle** (1983). [Estimates of the Variance of U. S. Inflation Based upon the ARCH Model](https://doi.org/10.2307/1992480). *Journal of Money, Credit and Banking*.
- **Robert F. Engle and C. W. J. Granger** (1987). [Co-Integration and Error Correction: Representation, Estimation, and Testing](https://doi.org/10.2307/1913236). *Econometrica*.
- **Mark B. Garman and Michael J. Klass** (1980). [On the Estimation of Security Price Volatilities from Historical Data](https://www.jstor.org/stable/2352358). *The Journal of Business*.
- **Jim Gatheral et al.** (2014). [Volatility is rough](https://doi.org/10.48550/arXiv.1410.3394).
- **James D. Hamilton** (1989). [A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle](https://doi.org/10.2307/1912559). *Econometrica*.
- **Matthew D. Hoffman and Andrew Gelman** (2011). [The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo](http://arxiv.org/abs/1111.4246). *arXiv:1111.4246 [cs, stat]*.
- **Blanka Horvath et al.** (2021). [Clustering Market Regimes Using the Wasserstein Distance](https://doi.org/10.2139/ssrn.3947905).
- **Søren Johansen and Katarina Juselius** (1990). [Maximum Likelihood Estimation and Inference on Cointegration — with Applications to the Demand for Money](https://doi.org/10.1111/j.1468-0084.1990.mp52002003.x). *Oxford Bulletin of Economics and Statistics*.
- **Stephen Marra** (2023). [Time-Series Techniques: Estimating Volatility](https://doi.org/10.3905/jpm.2023.1.475). *The Journal of Portfolio Management*.
- **Alan Moreira and Tyler Muir** (2017). [Volatility-Managed Portfolios](https://doi.org/10.1111/jofi.12513). *The Journal of Finance*.
- **Daniel B. Nelson** (1991). [Conditional Heteroskedasticity in Asset Returns: A New Approach](https://doi.org/10.2307/2938260). *Econometrica*.
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.
- **Yizhan Shu and John M. Mulvey** (2025). [Dynamic Factor Allocation Leveraging Regime-Switching Signals](https://doi.org/10.3905/jpm.2024.1.649). *The Journal of Portfolio Management*.
- **Sophia Sun and Rose Yu** (2025). [Conformal Prediction for Time-series Forecasting with Change Points](https://doi.org/10.48550/arXiv.2509.02844).
- **A. Sinem Uysal and John M. Mulvey** (2021). [A Machine Learning Approach in Regime-Switching Risk Parity Portfolios](https://doi.org/10.3905/jfds.2021.1.057). *The Journal of Financial Data Science*.
- **Dennis Yang and Qiang Zhang** (2000). [Drift‐Independent Volatility Estimation Based on High, Low, Open, and Close Prices](https://doi.org/10.1086/209650). *The Journal of Business*.
