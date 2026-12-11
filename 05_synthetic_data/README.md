<a id="chapter-5-synthetic-financial-data"></a>

# 第 5 章：合成金融数据

金融研究只有一条已实现的价格路径，而研究过程又会反复搜索这条路径；仅此一点就足以使回测变得脆弱。本章探讨如何生成更多值得信赖的路径：生成器必须保留什么、如何检验它是否做到，以及为此需要付出多少隐私代价和实现投入。本章介绍经典仿真基线、GAN、扩散模型和基于 LLM 的表格数据生成，并用同一套评估方法检验它们，因为在这里，验证流程比架构选择更重要。

<a id="learning-objectives"></a>

## 学习目标

* 解释为什么交易研究受历史路径限制，以及自适应搜索和多重检验如何夸大表面回测表现。
* 使用自助法和随机波动率模型等经典仿真基线，作为合成数据生成的可解释基准。
* 选择与数据结构和下游目标匹配的合成数据方法，包括用于时间序列和表格金融数据的学习型生成器。
* 使用风格化事实、依赖结构和任务驱动评估方法诊断生成数据，包括 Train-Synthetic-Test-Real 比较。
* 评估隐私和生成器特定风险，包括泄漏、偏差放大、对生成器过拟合，以及场景新颖性不足。

<a id="sections"></a>

## 章节结构

<a id="51-the-quants-dilemma"></a>

### 5.1 量化研究者的困境

本节说明，即使尚未使用任何生成模型，回测也十分脆弱。策略研究具有自适应性，而且只能观察有限的历史路径，因此强劲的样本内结果可能只反映有利的历史和反复搜索。本节据此引出合成数据：它可以把稳健性分析扩展到单条已实现市场路径之外，但任何有用的生成器都必须保留金融数据的风格化事实。

<a id="52-evaluating-synthetic-financial-data"></a>

### 5.2 合成金融数据评估

本节先于生成器介绍，为本章后续内容确立评估标准。合成数据看起来合理，仍可能无法使用，因为金融数据的重要结构存在于罕见事件、依赖关系的变化和条件动态中，而不是分布中心。本节介绍全章采用的三个评估维度：保真度、效用和隐私；三者彼此存在权衡，并不会同步改善。

<a id="53-classical-simulation-baselines"></a>

### 5.3 经典仿真基线

本节为全章建立方法上的约束：不直接跳到深度生成器，而是先介绍自助法、GBM、跳跃扩散、均值回复、Heston 和 GARCH。这些方法仍是重要基线，因为它们可解释、样本效率高，也更容易验证。它们定义了学习型生成器应在真正重要的诊断维度上超越的基准。

- [`00_classical_simulation`](00_classical_simulation.ipynb)：用 GBM、跳跃扩散、均值回复、Heston 和 GARCH 模拟收益路径，并通过 IID、区块自助法和平稳自助法对真实收益进行重采样，再检验这些方法能否重现肥尾和波动率聚集。学习型生成器必须在这些基线上有所超越。本 Notebook 使用 ETF 数据。

<a id="54-generative-model-taxonomy"></a>

### 5.4 生成模型分类

本节为后续内容提供概念图谱。它区分判别式建模与生成式建模，并把 VAE、GAN、扩散模型和基于 LLM 的表格生成器视为学习联合分布而不是手工指定分布的不同方法。架构选择的实质，是保留下游用途所需的数据结构。

<a id="55-gans-for-financial-time-series"></a>

### 5.5 面向金融时间序列的 GAN

这是本章最具区分度的模型综述。本节从基本对抗训练框架出发，再介绍 TimeGAN、Tail-GAN、Sig-CWGAN 和 GT-GAN 等金融专用变体，说明它们如何分别处理基础 GAN 在时间结构、尾部风险、路径保真度或不规则时间戳方面的具体不足。重点不是要判断哪种 GAN 普遍最好，而是判断哪种归纳偏置与任务及其失效模式相匹配。

- [`01_timegan`](01_timegan.ipynb)：实现 TimeGAN（Yoon、Jarrett 和 van der Schaar，NeurIPS 2019），这是合成金融时间序列生成的基础架构。使用 multi_stock_data、state_dict 和 us_equities 数据。
- [`02_tailgan_tail_risk`](02_tailgan_tail_risk.ipynb)：实现 Tail-GAN（Cont、Xu 和 Zhang，2022）。该 GAN 架构使用可微排序，在合成金融情景中保留尾部风险特征（VaR、ES）。使用 etf_returns、etfs 和 state_dict 数据。
- [`03_sigcwgan_signatures`](03_sigcwgan_signatures.ipynb)：构建无条件 Sig-Wasserstein GAN。它以预期路径签名之间的解析距离取代学习型判别器，并说明条件 Sig-CWGAN 如何扩展这一方法。使用 S&P 500 对数收益。需要 `py312` profile，详见本文件末尾的说明。
- [`04_gtgan_irregular`](04_gtgan_irregular.ipynb)：实现一个受 GT-GAN 启发的模型（基于 Jeon 等人，NeurIPS 2022），用 Neural ODE 处理时间戳天然不规则的时间序列。使用第 3 章通过 Databento bar sampling 生成的 NVDA dollar bars。

<a id="56-diffusion-models-for-financial-time-series"></a>

### 5.6 面向金融时间序列的 Diffusion Model

本节把扩散模型作为对抗训练之外通常更稳定的有力选择。内容解释去噪框架、扩散模型为什么能够拟合金融收益结构、条件引导如何支持面向市场状态的压力测试，以及 Diffusion-TS 为什么是顺序金融数据的有用参考设计。它是本章最接近通用学习型生成器的候选方法，但仍需严格验证并与具体用途对齐。

- [`05_diffusion_ts`](05_diffusion_ts.ipynb)：实现 Diffusion-TS（Yuan & Qiao, ICLR 2024），该扩散模型把去噪预测分解为趋势项（多项式回归）和季节项（傅里叶基）。这种可解释结构鼓励模型区分缓慢漂移和周期模式，类似经典 STL 分解，但在扩散框架内端到端学习。

<a id="57-llms-for-structured-financial-data"></a>

### 5.7 用 LLM 生成结构化金融数据

本节把合成数据从收益序列扩展到混合类型金融表格。通过序列化、GReaT 工作流和基于约束的后处理，说明 LLM 可如何用于信用、客户和基本面数据。LLM 擅长处理异构模式，但也会带来无效记录、数值保真度和隐私泄漏等新风险。

- [`06_llm_tabular_great`](06_llm_tabular_great.ipynb)：使用真实的 be-great 库实现 GReaT（Generate Realistic Tabular Data），用 LLM 生成合成金融表格数据。使用 etf_tabular_data、etfs、from_dir 数据。

<a id="58-applying-the-fidelity-utility-privacy-framework"></a>

### 5.8 应用保真度-效用-隐私框架

这是本章的方法中心。本节强调验证比架构更重要，并围绕保真度、效用和隐私组织评估：TSTR（Train-Synthetic-Test-Real）是主要的任务型基准，泄漏或差分隐私检查则作为隐私控制。该框架使合成数据从模型实验转变为可以在研究工作流中治理和评估的对象。

- [`07_dp_gan`](07_dp_gan.ipynb)：使用 Opacus（PyTorch 官方差分隐私库）演示差分隐私（DP）在生成模型训练中的应用。Notebook 训练一个带正式隐私保证的 GAN，以限制个体记录的信息泄漏。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 05_synthetic_data/<notebook>.py

# 测试模式（Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "05_synthetic_data"
```

> 运行时间提示（冷启动，且无缓存检查点）：
> - `01_timegan`：约 12 分钟，建议 GPU
> - `02_tailgan_tail_risk`：冷启动约 6 分钟；有缓存检查点时少于 30 秒，建议 GPU
> - `04_gtgan_irregular`：约 6 分钟，建议 GPU
> - `05_diffusion_ts`：约 5 分钟，建议 GPU
> - `06_llm_tabular_great`：约 13 分钟，需要 GPU（微调 distilgpt2）
> - `07_dp_gan`：约 8 分钟，建议 GPU

> `03_sigcwgan_signatures` 需要 `py312` Docker profile（signatory 和 esig 仅支持 x86 架构）：
> ```bash
> docker compose --profile py312 run --rm py312 python 05_synthetic_data/03_sigcwgan_signatures.py
> ```

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [ACF 与 PACF 的解读](https://ml4trading.io/primer/acf-and-pacf-interpretation/)
- [贝叶斯定理与后验分布](https://ml4trading.io/primer/bayes-theorem-and-posterior-distributions/)
- [因果、混杂与看似有效信号的误导](https://ml4trading.io/primer/causality-confounding-and-why-good-signals-can-be-misleading/)
- [用于模拟和验证的金融时间序列典型事实](https://ml4trading.io/primer/stylized-facts-of-financial-time-series-for-simulation-and-validation/)

**进阶**

- [相关金融时间序列的 bootstrap 方法](https://ml4trading.io/primer/bootstrap-methods-for-dependent-financial-time-series/)
- [有限样本下的尾部风险估计](https://ml4trading.io/primer/tail-risk-estimation-under-finite-samples/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Martín Abadi et al.** (2016). [Deep Learning with Differential Privacy](https://doi.org/10.1145/2976749.2978318).
- **David H. Bailey and Marcos Lopez de Prado** (2014). [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://doi.org/10.2139/ssrn.2460551).
- **David H. Bailey et al.** (2015). [The Probability of Backtest Overfitting](https://doi.org/10.2139/ssrn.2326253).
- **Tim Bollerslev** (1986). [Generalized autoregressive conditional heteroskedasticity](https://doi.org/10.1016/0304-4076(86)90063-1). *Journal of Econometrics*.
- **Vadim Borisov et al.** (2023). [Language Models are Realistic Tabular Data Generators](https://doi.org/10.48550/arXiv.2210.06280).
- **Adil Rengim Cetingoz and Charles-Albert Lehalle** (2025). [Synthetic Data for Portfolios: A Throw of the Dice Will Never Abolish Chance](https://arxiv.org/abs/2501.03993v5).
- **R. Cont** (2001). [Empirical properties of asset returns: stylized facts and statistical issues](https://doi.org/10.1080/713665670). *Quantitative Finance*.
- **Rama Cont et al.** (2025). [Tail-GAN: Learning to Simulate Tail Risk Scenarios](https://doi.org/10.48550/arXiv.2203.01664).
- **Prafulla Dhariwal and Alex Nichol** (2021). [Diffusion Models Beat GANs on Image Synthesis](https://arxiv.org/abs/2105.05233v4).
- **Florian Eckerli and Joerg Osterrieder** (2021). [Generative Adversarial Networks in finance: an overview](https://doi.org/10.48550/arXiv.2106.06364).
- **Xuefeng Gao et al.** (2025). [Factor-Based Conditional Diffusion Model for Portfolio Optimization](https://doi.org/10.48550/arXiv.2509.22088).
- **Jonathan Ho and Tim Salimans** (2022). [Classifier-Free Diffusion Guidance](https://doi.org/10.48550/arXiv.2207.12598).
- **Jonathan Ho et al.** (2020). [Denoising Diffusion Probabilistic Models](http://arxiv.org/abs/2006.11239). *arXiv:2006.11239 [cs, stat]*.
- **Jinsung Jeon et al.** (2022). [GT-GAN: General Purpose Time Series Synthesis with Generative Adversarial Networks](https://proceedings.neurips.cc/paper_files/paper/2022/hash/f03ce573aa8bce26f77b76f1cb9ee979-Abstract-Conference.html). *Advances in Neural Information Processing Systems*.
- **Sohyeon Kwon and Yongjae Lee** (2024). [Can GANs Learn the Stylized Facts of Financial Time Series?](https://doi.org/10.48550/arXiv.2410.09850).
- **Hao Ni et al.** (2020). [Conditional Sig-Wasserstein GANs for Time Series Generation](http://arxiv.org/abs/2006.05421). *arXiv:2006.05421 [cs, stat]*.
- **Dimitris N. Politis and Joseph P. Romano** (1994). [The Stationary Bootstrap](https://doi.org/10.2307/2290993). *Journal of the American Statistical Association*.
- **Marcos López de Prado** (2022). [Type I and Type II Errors of the Sharpe Ratio under Multiple Testing](https://doi.org/10.3905/jpm.2022.1.403). *The Journal of Portfolio Management*.
- **Tomonori Takahashi and Takayuki Mizuno** (2024). [Generation of synthetic financial time series by diffusion models](https://doi.org/10.48550/arXiv.2410.18897).
- **Jinsung Yoon et al.** (2019). [Time-series Generative Adversarial Networks](http://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks.pdf). *Curran Associates, Inc.*.
- **Xinyu Yuan and Yan Qiao** (2024). [Diffusion-TS: Interpretable Diffusion for General Time Series Generation](https://arxiv.org/abs/2403.01742v3).
