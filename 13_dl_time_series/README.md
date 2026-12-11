<a id="chapter-13-deep-learning-for-time-series"></a>

# 第 13 章：时间序列深度学习

第 11 和第 12 章将预测视作横截面问题：给定今天的特征，预测未来的标签。本章聚焦于一个范围更窄的问题：观测值的*顺序*何时包含横截面模型无法捕捉的信号？又有哪些架构能够提取这些信号？

本章给出的结论相较于这个主题通常的表述更为审慎。循环网络付出了顺序计算的代价，却未换来相称的精度提升；取代它们的 Transformer 一代，在标准基准上曾被线性基线超越；而在全书自己的案例研究中，深度学习明确胜出的证据范围很窄。这里的 Notebook 让读者逐一检验这些结论，而非只听作者陈述。

<a id="learning-objectives"></a>

## 学习目标

* 解释循环序列模型为何会成为长上下文预测任务中的计算与优化瓶颈
* 比较几种主要的时间序列建模思路：基于分解、基于注意力、状态空间模型，以及强线性基线，并说明各自最适用的场景
* 使用强基线和诊断方法，包括线性模型与 walk-forward 评估，判断序列模型的复杂度是否有充分理由
* 区分现代时间序列 Transformer 变体的设计逻辑，包括 PatchTST、iTransformer 和 TFT，并联系多变量结构、协变量与预测期限理解这些设计选择
* 判断金融预测问题何时应采用带序列输入的直接面板回归，而不是多步时间序列预测
* 评估时间序列基础模型在金融任务中的适配方式，并考虑迁移不匹配和预训练数据污染的影响
* 运用 MC Dropout 和深度集成等实用的不确定性估计方法，为风险意识下的交易决策提供依据

<a id="sections"></a>

## 各节内容

<a id="131-recurrent-networks-and-their-limits"></a>

### 13.1 循环网络及其局限

本节回顾历史基线与瓶颈。LSTM 缓解了梯度消失问题，但循环结构仍要求顺序计算，在处理较长序列时也仍有困难。本章后续介绍的各种架构，都是试图摆脱这一瓶颈。

- [`01_core_architectures`](01_core_architectures.ipynb) - 在同一面板数据上比较 MLP、1D-CNN、LSTM 和 GRU，采用以每个样本目标日期为基准的清理式三分切分。测量单个训练步骤的耗时，而非整次训练的耗时，因此比较的是架构本身，而非共享硬件上相邻运行的差异；此外还在固定评分日期的条件下扫描窗口长度。

<a id="132-n-beats-and-explicit-decomposition"></a>

### 13.2 N-BEATS 与显式分解

N-BEATS 通过结构设计来应对循环网络瓶颈：基函数将趋势和季节性明确纳入预测，而不是让网络自行选择是否学习这些成分。

- [`02_nbeats_interpretable`](02_nbeats_interpretable.ipynb) - 在 PyTorch 中从零构建通用版和可解释版 N-BEATS，并如实解读分解结果：一个模块*被允许*表达什么，以帮助生成预测；这并不意味着它揭示了序列本身的规律。本 notebook 展示了留出分区完全位于训练区间之外，并指出最后一个模块的反向预测头根本没有收到梯度。

<a id="133-attention-for-time-series"></a>

### 13.3 用于时间序列的注意力

本节介绍 Transformer 如何进入预测领域，以及为使其适用于时间数据而必须做出的改变：分块、位置编码和解码器设计。本节既讨论其潜力，也同样关注其中的陷阱。

<a id="134-linear-baselines-versus-transformers"></a>

### 13.4 线性基线与 Transformer 的比较

本节体现了本章思路上的转折。Zeng 及其合作者显示，简单线性模型的表现胜过了一代 Transformer 变体。本节以更严格的标准取代对架构的热衷：只有先胜过强有力的简单基线，复杂模型才值得考虑。

- [`03_great_debate`](03_great_debate.ipynb) - 在 ETF 日收益数据上比较 Linear、D-Linear、N-Linear 与原始 Transformer，并运行让原始批评更有说服力的乱序诊断。该诊断同时测量误差变化和预测值的移动幅度，因为仅看前者无法判断模型是否利用了时间顺序。

<a id="135-modern-transformer-variants"></a>

### 13.5 现代 Transformer 变体

本节介绍经过上述批评后的新一代模型，将其视作针对不同结构问题的解法，而非一味的进步：局部模式、变量间依赖，以及富含协变量的预测。

- [`04_transformers`](04_transformers.ipynb) - PatchTST 将一小段连续交易日作为一个 token；iTransformer 则将某个特征的完整历史作为一个 token。二者改变的是 token *所表示的内容*，而非扩大模型规模。本 notebook 分别读取 iTransformer 每个注意力头的结果，而不对其求平均，并说明注意力权重能够以及不能够告诉我们什么。

<a id="136-alternative-architectures-and-foundation-models"></a>

### 13.6 替代架构与基础模型

本节超越前文的主要争论，讨论卷积、混合架构、状态空间模型、图像编码和预训练预测模型。这里不是升级方案目录，而是将每种方法与上下文长度、协变量结构、计算资源以及金融领域特有的迁移差距联系起来。

- [`05_tcn`](05_tcn.ipynb) - 介绍时序卷积网络：通过填充和裁剪实现因果卷积，每层将空洞率加倍，并使用残差块。本 notebook 区分裁剪实际保证的性质与防止目标值进入输入的处理；后者由窗口构造实现。
- [`06_tsmixer`](06_tsmixer.ipynb) - 去除注意力和卷积，仅保留全连接层，并一次沿一个轴应用。本 notebook 推导了计算开销，并打印参数量供读者核对。
- [`07_mamba_ssm`](07_mamba_ssm.ipynb) - 使用清晰易读的 Python 循环实现选择性状态空间模型，并在代码中标明和定位它与参考实现的四处差异。本 notebook 区分了使扫描达到线性时间复杂度的机制与使其能够并行化的机制。
- [`08_cnn_image_encoding`](08_cnn_image_encoding.ipynb) - 将每个窗口转换为 Gramian angular field 和 Markov transition field，再把两种编码交给图像 CNN。两种编码都在窗口内部进行归一化，因此网络接收数据之前，收益的水平和范围信息已被去除。由于标签是收益，这一点需要明确说明。
- [`09_foundation_models`](09_foundation_models.ipynb) - 在同一个单变量上下文上，将 Chronos 和 TinyTimeMixer 零样本预测与 LSTM、面板数据拟合的 Ridge 模型进行比较。本 notebook 说明了以一个量的预测和另一个量的标签计算 rank-IC 能支持何种结论，并指出预训练数据是任何时间切分都无法检查的泄漏途径。

<a id="137-a-practical-framework"></a>

### 13.7 实用框架

本节将前述综述转化为决策流程：逐级比较基线、诊断问题，并认识到任务如何设定往往比模型多复杂更重要。

- [`11_library_landscape`](11_library_landscape.ipynb) - 分别用原生 PyTorch、sktime 和 Darts 编写相同的单变量预测，并比较实现体验。各行的准确率不可直接比较，本 notebook 也明确指出了这一点；其中包含 last-value 基线，因为只有它与这些方法的比较口径一致，而且它胜出了。
- [`12_case_study_insights`](12_case_study_insights.ipynb) - 读取 registry，而不重新训练模型：在含有深度学习管道的案例研究中比较 LSTM、NLinear、TSMixer、TCN 和 PatchTST，并与第 11、12 章中的线性、梯度提升和 TabM 基线对照。所有比较都限制在覆盖相同折与日期的配置之间。

<a id="138-quantifying-prediction-uncertainty"></a>

### 13.8 量化预测不确定性

本节连接预测与行动。仅有点预测不足以决定仓位规模；两个预期收益相同但置信度不同的预测，不应对应相同的风险敞口。

- [`10_uncertainty`](10_uncertainty.ipynb) - MC Dropout 和深度集成能够给出预测分布的离散程度，但都无法保证覆盖率，实测覆盖率表清楚展示了这一点。Split-conformal 校准可补上这一保证；不过，该方法依赖可交换性假设，而本设置有两处违反。计算分位数时会说明这两处违反。

<a id="139-case-study-insights"></a>

### 13.9 案例研究中的发现

汇总结果见 [`12_case_study_insights`](12_case_study_insights.ipynb)。结论刻意保持审慎：在全书的证据范围内，深度学习明确胜出的场景很少；简单序列模型往往胜过更复杂的预测架构；强表格基线仍然难以超越。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录运行
uv run python 13_dl_time_series/<notebook>.py

# 测试模式（通过 Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "13_dl_time_series"
```

> 除 `12_case_study_insights` 外，第 13 章的每个 notebook 都会在 GPU 上训练 PyTorch（使用 `ml4t-gpu` Docker 镜像）；`12_case_study_insights` 只读取 registry，只需 `ml4t` 镜像。
>
> 下表记录在本机（NVIDIA RTX 3090）测得的运行时间和进程内存峰值。内存数据是最大进程的主机 RSS，不是 GPU 显存。
>
> | Notebook | 运行时间 | 主机 RSS 峰值 |
> |---|---|---|
> | `01_core_architectures` | 7 min | 2.0 GB |
> | `02_nbeats_interpretable` | 51 s | 1.5 GB |
> | `03_great_debate` | 38 s | 1.6 GB |
> | `04_transformers` | 2 min 13 s | 4.9 GB |
> | `05_tcn` | 50 s | 4.9 GB |
> | `06_tsmixer` | 55 s | 4.9 GB |
> | `07_mamba_ssm` | 2 min 39 s | 4.9 GB |
> | `08_cnn_image_encoding` | 34 s | 3.5 GB |
> | `09_foundation_models` | 3 min 33 s | 3.1 GB |
> | `10_uncertainty` | 3 min 49 s | 4.8 GB |
> | `11_library_landscape` | 23 s | 2.2 GB |
> | `12_case_study_insights` | 16 s | 1.2 GB |
>
> 无需 API 密钥。`09_foundation_models` 和 `11_library_landscape` 首次运行时会下载 HuggingFace 检查点，之后会将其缓存。
>
> `12_case_study_insights` 会读取各案例的 `case_studies/<cs>/run_log/registry.db`，并要求该案例中各架构对应的训练 notebook（`dl_lstm.py`、`dl_nlinear.py`、`dl_tsmixer.py`、`dl_tcn.py`、`dl_patchtst.py`）已将运行结果写入其中。没有合格运行结果的案例会显示为空行，而不会被视为失败。

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [ACF 与 PACF 的解读](https://ml4trading.io/primer/acf-and-pacf-interpretation/)
- [平稳性与单位根](https://ml4trading.io/primer/stationarity-and-unit-roots/)
- [信息系数](https://ml4trading.io/primer/the-information-coefficient/)
- [神经网络训练](https://ml4trading.io/primer/training-neural-networks/)
- [时间序列的滚动前推验证](https://ml4trading.io/primer/walk-forward-validation-for-time-series/)

**进阶**

- [时间依赖下的贝叶斯超参数优化](https://ml4trading.io/primer/bayesian-hyperparameter-optimization-under-temporal-dependence/)
- [傅里叶变换基础](https://ml4trading.io/primer/fourier-transform-foundations/)
- [损失函数、误差指标及其盲点](https://ml4trading.io/primer/loss-functions-error-metrics-and-what-they-hide/)
- [从 Kalman 直觉到 Mamba 的状态空间模型](https://ml4trading.io/primer/state-space-models-from-kalman-intuition-to-mamba/)
- [深度时间序列模型的不确定性估计与校准](https://ml4trading.io/primer/uncertainty-estimation-and-calibration-for-deep-time-series-models/)

**高级**

- [金融 conformal 预测的覆盖率、可交换性与漂移](https://ml4trading.io/primer/conformal-prediction-in-finance-coverage-exchangeability-and-drift/)
- [将不确定性作为特征](https://ml4trading.io/primer/uncertainty-as-a-feature/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Abdul Fatir Ansari et al.** (2025). [Chronos-2: From Univariate to Universal Forecasting](https://arxiv.org/abs/2510.15821).
- **Abdul Fatir Ansari et al.** (2024). [Chronos: Learning the Language of Time Series](https://doi.org/10.48550/arXiv.2403.07815).
- **Adir Saly-Kaufmann et al.** (2026). [Deep Learning for Financial Time Series: A Large-Scale Benchmark of Risk-Adjusted Performance](https://doi.org/10.48550/arXiv.2603.01820).
- **Agostino Capponi et al.** (2025). [The Nonstationarity-Complexity Tradeoff in Return Prediction](https://doi.org/10.2139/ssrn.5980654).
- **Ailing Zeng et al.** (2022). [Are Transformers Effective for Time Series Forecasting?](https://doi.org/10.48550/arXiv.2205.13504).
- **Albert Gu and Tri Dao** (2024). [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://doi.org/10.48550/arXiv.2312.00752).
- **Ashish Vaswani et al.** (2017). [Attention Is All You Need](http://arxiv.org/abs/1706.03762). *arXiv:1706.03762 [cs]*.
- **Balaji Lakshminarayanan et al.** (2017). [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html). *Curran Associates, Inc.*.
- **Boris N. Oreshkin et al.** (2019). [N-BEATS: Neural basis expansion analysis for interpretable time series forecasting](https://openreview.net/forum?id=r1ecqn4YwB).
- **Bryan Lim and Stefan Zohren** (2021). [Time-series forecasting with deep learning: a survey](https://doi.org/10.1098/rsta.2020.0209). *Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences*.
- **Bryan Lim et al.** (2021). [Temporal Fusion Transformers for interpretable multi-horizon time series forecasting](https://doi.org/10.1016/j.ijforecast.2021.03.012). *International Journal of Forecasting*.
- **Cristian Challu et al.** (2022). [N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting](https://arxiv.org/abs/2201.12886v6).
- **Eghbal Rahimikia et al.** (2025). [Re(Visiting) Time Series Foundation Models in Finance](https://doi.org/10.2139/ssrn.5770562).
- **Jingwen Jiang et al.** (2020). [(Re-)Imag(in)ing Price Trends](https://doi.org/10.2139/ssrn.3756587).
- **P.J. Werbos** (1990). [Backpropagation through time: what it does and how to do it](https://doi.org/10.1109/5.58337). *Proceedings of the IEEE*.
- **Sepp Hochreiter and Jürgen Schmidhuber** (1996). LSTM can solve hard long time lag problems. *MIT Press*.
- **Sepp Hochreiter et al.** (2001). Gradient flow in recurrent nets: the difficulty of learning long-term dependencies.
- **Shaojie Bai et al.** (2018). [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271v2).
- **Si-An Chen et al.** (2023). [TSMixer: An All-MLP Architecture for Time Series Forecasting](https://arxiv.org/abs/2303.06053).
- **Slawek Smyl** (2020). [A hybrid method of exponential smoothing and recurrent neural networks for time series forecasting](https://doi.org/10.1016/j.ijforecast.2019.03.017). *International Journal of Forecasting*.
- **Syama Sundar Rangapuram et al.** (2018). Deep State Space Models for Time Series Forecasting.
- **Taha Aksu et al.** (2024). [GIFT-Eval: A Benchmark For General Time Series Forecasting Model Evaluation](https://arxiv.org/abs/2410.10393v2).
- **Xu Liu et al.** (2024). [Moirai-MoE: Empowering Time Series Foundation Models with Sparse Mixture of Experts](https://doi.org/10.48550/arXiv.2410.10469).
- **Yarin Gal and Zoubin Ghahramani** (2016). [Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning](https://proceedings.mlr.press/v48/gal16.html). *PMLR*.
- **Yifan Hu et al.** (2025). [FinMamba: Market-Aware Graph Enhanced Multi-Level Mamba for Stock Movement Prediction](https://arxiv.org/abs/2502.06707v1).
- **Yijia Xiao et al.** (2025). [TradingAgents: Multi-Agents LLM Financial Trading Framework](https://doi.org/10.48550/arXiv.2412.20138).
- **Yong Liu et al.** (2023). [iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](https://arxiv.org/abs/2310.06625v4).
- **Yuqi Nie et al.** (2023). [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://doi.org/10.48550/arXiv.2211.14730).
- **Yusuf Meric Karadag et al.** (2025). [ms-Mamba: Multi-scale Mamba for Time-Series Forecasting](https://arxiv.org/abs/2504.07654v2).
- **Zhongzheng Qiao et al.** (2026). [It's TIME: Towards the Next Generation of Time Series Forecasting Benchmarks](https://arxiv.org/abs/2602.12147). *ICML*.
- **Zihao Zhang et al.** (2019). [DeepLOB: Deep Convolutional Neural Networks for Limit Order Books](https://doi.org/10.1109/TSP.2019.2907260). *IEEE Transactions on Signal Processing*.
