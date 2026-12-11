<a id="chapter-14-latent-factor-models"></a>

# 第 14 章：潜在因子模型

已有数百种收益预测因子发表，本章不讨论该选哪一种，而是先回答一个前置问题：给定收益和特征面板数据，能从数据本身提取出什么共同结构？我们可以相信这种结构表达了什么？

六种估计方法中，有四种沿用本章的三阶段框架，并且都在第一阶段作出改动，但方式并不相同。PCA 最大化可解释协方差；RP-PCA 在目标函数中加入定价误差惩罚项；IPCA 则改变参数化方式，使因子载荷成为特征的线性函数；条件自编码器则将这一映射改为非线性。SDF 和监督自编码器完全脱离这一框架：前者直接学习定价对象，后者则端到端预测收益。在 notebook 对这些估计方法进行比较时，结果无法归结为某一个单独差异。

本章反复强调的区别在于解释协方差与定价收益并非一回事。一个成分可能解释了面板的大部分方差，却与预期收益毫无关系；低方差方向也可能具有定价能力。本章有几个 notebook 得出的区间跨越零值；报告中会直接说明这一点，而不是只展示点估计的排序。

<a id="learning-objectives"></a>

## 学习目标

* 区分解释协方差的因子与具有定价能力的因子，并说明这一区别为何会影响预测、风险分解和交易
* 在收益面板上实现 PCA，将主成分理解为风险维度或特征组合，并诊断协方差噪声、成分选择和载荷不稳定性
* 解释 IPCA 与 RP-PCA 如何通过特征条件化 beta 和定价误差惩罚扩展 PCA，并判断何时它们比单纯最大化方差更合适
* 实现带有验证集选取检查点和集成平均的条件自编码器，并将其重建质量与前向排序能力区分开来
* 解释对抗式 SDF 估计如何施加无套利约束，以及该目标与重建目标有何区别
* 跨面板、跨目标比较潜在因子估计方法，并据实解读区间相互重叠的比较结果

<a id="sections"></a>

## 各节内容

<a id="141-making-the-case-for-latent-factors"></a>

### 14.1 说明潜在因子的意义

本节将因子大全重新界定为建模问题，而不是因子选择问题，并介绍解释协方差的因子与具有定价能力的因子之间的区别。这一区别构成本章其余内容的主线。

<a id="142-extracting-latent-factors-with-pca"></a>

### 14.2 使用 PCA 提取潜在因子

本节介绍线性代数的核心方法，以及它在金融面板数据中的局限：高维协方差估计的噪声、方差与定价能力之间的差异，以及成分在不同样本间的变化。

- [`01_pca_equity_sectors`](01_pca_equity_sectors.ipynb) - 对行业 ETF 收益执行 PCA，为载荷计算 bootstrap 置信区间，并滚动分解因子结构。本 notebook 将这些成分解读为市场因子和轮动因子，并在解释载荷之前先检验它是否显著异于零。

<a id="143-eigenportfolios-for-equity-strategies"></a>

### 14.3 股票策略的特征组合

本节将特征向量解读为投资组合权重，使分解结果能够用于风险模型或统计套利组合。

- [`02_eigenportfolios`](02_eigenportfolios.ipynb) - 对流动性最高的 500 只美国股票执行 PCA，得到经 gross 归一化的特征组合，并分析行业载荷、层次 PCA、残差持续性诊断和双速协方差估计。本 notebook 在滚动分解中区分符号不确定性与真正的子空间漂移，也就是区分成分仅发生翻转与成分本身发生改变，并呈现风险分解而不附带交易效果的主张。

<a id="144-decoding-the-yield-curve"></a>

### 14.4 分解收益率曲线

这是 PCA 最清楚的实证成功案例。水平、斜率和曲率几乎解释了收益率曲线的全部变化，这也是潜在因子在固定收益领域最少受到质疑的原因。

- [`03_yield_curve_decomposition`](03_yield_curve_decomposition.ipynb) - 将美国国债收益率变化分解为三个成分，并将其用于因子对冲。整个 notebook 仅作描述性分析：没有预测目标、没有模型选择，也没有业绩主张；其中还解释了为什么此处不适用训练集/测试集切分。

<a id="145-bridging-economics-and-statistics-with-advanced-models"></a>

### 14.5 通过高级模型连接经济学与统计学

本节介绍超越单纯方差提取的前两种方法：IPCA 让特征决定随时间变化的 beta；RP-PCA 则将估计目标转向具有定价能力的方向。

- [`04_ipca`](04_ipca.ipynb) - 在载荷矩阵已知的合成面板上运行交替最小二乘，使子空间恢复结果能与真实值比较，而非只作推测。随后将估计出的因子传入本章的三阶段预测适配器，但不预设这些因子具有可预测性。
- [`05_rp_pca`](05_rp_pca.ipynb) - 构造修正后的协方差矩阵，并扫描定价误差权重。本 notebook 分别报告训练集的均值拟合和评估集上的重建效果，并打印扫描过程中的各自范围，因为两者的变化幅度差异很大，而自动缩放坐标轴会掩盖这一点。

<a id="146-the-conditional-autoencoder"></a>

### 14.6 条件自编码器

本节介绍同一家族中的非线性方法：保留条件因子结构，只将线性载荷映射替换为神经网络。

- [`06_conditional_autoencoder`](06_conditional_autoencoder.ipynb) - 使用特征上的 beta 网络和联合估计的管理组合上的因子网络，训练同时期重建模型；另用一个 walk-forward 适配器预测下一期因子取值。集成平均是在资产预测层进行，而非载荷层，因为每个成员都有各自的旋转。

<a id="147-the-stochastic-discount-factor-and-the-supervised-autoencoder-models"></a>

### 14.7 随机贴现因子与监督自编码器模型

这两种模型因相反的原因脱离了三阶段框架：SDF 直接定价，因此没有因子历史可供预测；监督自编码器则直接进行预测，没有因子中间步骤。

- [`07_stochastic_discount_factor`](07_stochastic_discount_factor.ipynb) - 用投资组合权重网络对抗矩网络进行训练，并为资产层预测头另设一个 beta 网络。本 notebook 将评估定价核的因子 Sharpe 和定价误差，与评估排序的 rank IC 区分开来。
- [`08_supervised_autoencoder`](08_supervised_autoencoder.ipynb) - 重建头和两个分类头共用一个瓶颈层。每个验证折均按最长标签期限进行清理，测试窗口前还设置了同等长度的第二个隔离区。本 notebook 为每个预测期限报告 AUC 及其 block-bootstrap 区间，因为标签重叠会使朴素区间过窄。

<a id="148-case-study-insights"></a>

### 14.8 案例研究中的发现

本节将潜在因子估计方法与第 11 至 13 章的监督学习模型并列，考察案例研究 registry 中的证据。

- [`09_case_study_insights`](09_case_study_insights.ipynb) - 读取案例研究 registry，不进行模型训练。notebook 会打印所有排序结果，而不是把它们写进说明文字，因此 registry 重建后数字会随之更新，不会留下过时的描述句子。潜在因子与监督学习方法之间的差异基于内连接后的时间戳-实体键计算，因此每组差异都使用相同日期的相同资产。

<a id="149-summary"></a>

### 14.9 小结

四种基于适配器的方法共用第二、第三阶段；本章的比较是模型选择后的验证诊断，并非留出集测试。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录运行
uv run python 14_latent_factors/<notebook>.py

# 测试模式（通过 Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "14_latent_factors"
```

> `06_conditional_autoencoder`、`07_stochastic_discount_factor` 和
> `08_supervised_autoencoder` 使用 GPU 训练。`06_conditional_autoencoder` 在 `ml4t-py312` 镜像中运行，
> 另外两个在 `ml4t-gpu` 中运行；其余六个仅使用 CPU，并在 `ml4t` 中运行。
>
> 下表记录在本机（NVIDIA RTX 3090）测得的运行时间和进程内存峰值。内存数据是最大进程的主机 RSS，不是 GPU 显存。
>
> | Notebook | 运行时间 | 主机 RSS 峰值 |
> |---|---|---|
> | `01_pca_equity_sectors` | 15 s | 1.0 GB |
> | `02_eigenportfolios` | 19 s | 2.9 GB |
> | `03_yield_curve_decomposition` | 8 s | 1.0 GB |
> | `04_ipca` | 27 s | 1.0 GB |
> | `05_rp_pca` | 12 s | 1.1 GB |
> | `06_conditional_autoencoder` | 2 min 2 s | 3.7 GB |
> | `07_stochastic_discount_factor` | 50 s | 3.7 GB |
> | `08_supervised_autoencoder` | 6 min 45 s | 4.6 GB |
> | `09_case_study_insights` | 13 s | 1.1 GB |
>
> 无需 API 密钥。`04_ipca` 会自行生成面板数据，不读取任何数据集。
>
> `09_case_study_insights` 会读取每个案例的
> `case_studies/<cs>/run_log/registry.db` 以及相应运行所写入的预测产物，并要求潜在因子管道已将数据填入这些位置。
> 没有已登记潜在因子记录的案例不会出现在覆盖图中，且不会被视为失败。

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [协方差矩阵、估计及其失效原因](https://ml4trading.io/primer/covariance-matrices-estimation-and-why-they-break/)
- [特征值、特征向量与协方差几何](https://ml4trading.io/primer/eigenvalues-eigenvectors-and-the-geometry-of-covariance/)
- [假设检验与 p 值](https://ml4trading.io/primer/hypothesis-testing-and-p-values/)
- [动量与均值回归](https://ml4trading.io/primer/momentum-and-mean-reversion/)
- [多重检验与研究者陷阱](https://ml4trading.io/primer/multiple-testing-and-the-researchers-trap/)
- [信息系数](https://ml4trading.io/primer/the-information-coefficient/)
- [神经网络训练](https://ml4trading.io/primer/training-neural-networks/)

**进阶**

- [CAPM、APT 与 Fama–French：从 beta 到多因子定价](https://ml4trading.io/primer/capm-apt-and-fama-french-from-beta-to-multifactor-pricing/)
- [用线性模型理解经典统计检验](https://ml4trading.io/primer/classical-statistical-tests-as-linear-models/)
- [组合配置中的协方差收缩](https://ml4trading.io/primer/covariance-shrinkage-for-portfolio-allocation/)
- [HAC 标准误与稳健推断](https://ml4trading.io/primer/hac-standard-errors-and-robust-inference/)
- [多重检验、复现与因子动物园](https://ml4trading.io/primer/multiple-testing-replication-and-the-factor-zoo-after-the-replication-wars/)
- [解读信息系数：稳定性、ICIR 与期限衰减](https://ml4trading.io/primer/reading-the-information-coefficient-stability-icir-and-horizon-decay/)
- [随机贴现因子、无套利矩条件与 HJ 距离](https://ml4trading.io/primer/stochastic-discount-factors-no-arbitrage-moments-and-hj-distance/)

**高级**

- [条件因子结构：特征为何能预测载荷](https://ml4trading.io/primer/conditional-factor-structure-why-characteristics-predict-loadings/)
- [因子模拟组合](https://ml4trading.io/primer/factor-mimicking-portfolios/)
- [缺乏弹性的市场与资金流驱动的价格](https://ml4trading.io/primer/inelastic-markets-and-flow-driven-prices/)
- [金融 PCA 的随机矩阵理论](https://ml4trading.io/primer/random-matrix-theory-for-pca-in-finance/)
- [方差排名为何不同于定价排名：RP-PCA 的数学机制](https://ml4trading.io/primer/why-variance-rank-is-not-pricing-rank-the-math-behind-rp-pca/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Alexander Swade et al.** (2023). [Factor Zoo (.zip)](https://doi.org/10.2139/ssrn.4605976).
- **Amit Goyal** (2012). [Empirical cross-sectional asset pricing: a survey](https://doi.org/10.1007/s11408-011-0177-7). *Financial Markets and Portfolio Management*.
- **Andrew Y. Chen** (2024). [Most claimed statistical findings in cross-sectional return predictability are likely true](http://arxiv.org/abs/2206.15365).
- **Antoine Didisheim et al.** (2023). [Complexity in Factor Pricing Models](https://doi.org/10.3386/w31689).
- **Bryan T. Kelly et al.** (2019). [Characteristics are covariances: A unified model of risk and return](https://doi.org/10.1016/j.jfineco.2019.05.001). *Journal of Financial Economics*.
- **Bryan T. Kelly et al.** (2025). [Artificial Intelligence Asset Pricing Models](https://doi.org/10.3386/w33351).
- **Campbell R. Harvey** (2017). [Presidential Address: The Scientific Outlook in Financial Economics](https://doi.org/10.1111/jofi.12530). *The Journal of Finance*.
- **Campbell R. Harvey and Yan Liu** (2019). [A Census of the Factor Zoo](https://doi.org/10.2139/ssrn.3341728).
- **Campbell R. Harvey et al.** (2016). [...and the Cross-Section of Expected Returns](https://doi.org/10.1093/rfs/hhv059). *Review of Financial Studies*.
- **Damian Kisiel et al.** (2023). [Portfolio Transformer for Attention-Based Asset Allocation](https://doi.org/10.1007/978-3-031-23492-7_6). *Springer International Publishing*.
- **Eugene F. Fama and Kenneth R. French** (1993). [Common risk factors in the returns on stocks and bonds](https://doi.org/10.1016/0304-405X(93)90023-5). *Journal of Financial Economics*.
- **Eugene F. Fama and Kenneth R. French** (2015). [A five-factor asset pricing model](https://doi.org/10.1016/j.jfineco.2014.10.010). *Journal of Financial Economics*.
- **Francisco Barillas and Jay Shanken** (2018). [Comparing Asset Pricing Models](https://www.jstor.org/stable/26654648). *The Journal of Finance*.
- **Giuseppe A. Paleologo** (2025). The Elements of Quantitative Investing. *John Wiley & Sons*.
- **Gregory Connor and Robert Korajczyk** (2009). Factor Models of Asset Returns.
- **Guanhao Feng et al.** (2020). [Taming the Factor Zoo: A Test of New Factors](https://doi.org/10.1111/jofi.12883). *The Journal of Finance*.
- **Jinho Baik et al.** (2005). [Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices](https://doi.org/10.1214/009117905000000233). *The Annals of Probability*.
- **John H. Cochrane** (2011). [Presidential Address: Discount Rates](https://doi.org/10.1111/j.1540-6261.2011.01671.x). *The Journal of Finance*.
- **Kewei Hou et al.** (2015). [Digesting Anomalies: An Investment Approach](https://doi.org/10.1093/rfs/hhu068). *The Review of Financial Studies*.
- **Kewei Hou et al.** (2020). [Replicating Anomalies](https://doi.org/10.1093/rfs/hhy131). *The Review of Financial Studies*.
- **Kewei Hou et al.** (2021). [An Augmented q-Factor Model with Expected Growth*](https://doi.org/10.1093/rof/rfaa004). *Review of Finance*.
- **Luyang Chen et al.** (2021). [Deep Learning in Asset Pricing](https://doi.org/10.48550/arXiv.1904.00745).
- **Marco Avellaneda** (2019). [Hierarchical PCA and Applications to Portfolio Management](https://doi.org/10.48550/arXiv.1910.02310).
- **Marco Avellaneda and Jeong-Hyun Lee** (2010). [Statistical arbitrage in the US equities market](https://doi.org/10.1080/14697680903124632). *Quantitative Finance*.
- **Martin Lettau and Markus Pelger** (2020). [Estimating latent asset-pricing factors](https://doi.org/10.1016/j.jeconom.2019.08.012). *Journal of Econometrics*.
- **Matteo Bagnara** (2024). [Asset Pricing and Machine Learning: A critical review](https://doi.org/10.1111/joes.12532). *Journal of Economic Surveys*.
- **Nikolay Gospodinov et al.** (2014). [Misspecification-Robust Inference in Linear Asset-Pricing Models with Irrelevant Risk Factors](https://doi.org/10.1093/rfs/hht135). *The Review of Financial Studies*.
- **Nikolay Gospodinov et al.** (2017). [Spurious Inference in Reduced‐Rank Asset‐Pricing Models](https://ideas.repec.org//a/wly/emetrp/v85y2017ip1613-1628.html). *Econometrica*.
- **R. David McLean and Jeffrey Pontiff** (2016). [Does Academic Research Destroy Stock Return Predictability?](https://doi.org/10.1111/jofi.12365). *Journal of Finance*.
- **Robert B. Litterman and Josè Scheinkman** (1991). [Common Factors Affecting Bond Returns](https://doi.org/10.3905/jfi.1991.692347). *The Journal of Fixed Income*.
- **Ryan Engel et al.** (2025). [Scaling Conditional Autoencoders for Portfolio Optimization via Uncertainty-Aware Factor Selection](https://doi.org/10.1145/3768292.3770415). *ACM*.
- **Shihao Gu et al.** (2019). [Autoencoder Asset Pricing Models](https://doi.org/10.2139/ssrn.3335536).
- **Shihao Gu et al.** (2020). [Empirical Asset Pricing via Machine Learning](https://doi.org/10.1093/rfs/hhaa009). *The Review of Financial Studies*.
- **Stefano Giglio et al.** (2021). [Test Assets and Weak Factors](https://papers.ssrn.com/abstract=3884696).
- **Svetlana Bryzgalova et al.** (2025). [Forest through the Trees: Building Cross-Sections of Stock Returns](https://doi.org/10.1111/jofi.13477). *The Journal of Finance*.
- **Theis Ingerslev Jensen et al.** (2022). Is There a Replication Crisis in Finance?.
- **Thomas M. Idzorek et al.** (2024). [Domesticating the Factor Zoo with Economic Theory](https://doi.org/10.3905/jpm.2024.51.1.097). *The Journal of Portfolio Management*.
- **Yoontae Hwang et al.** (2025). [Deep Learning in Asset Management: Architectures, Applications, and Challenges](https://doi.org/10.3905/jpm.2025.1.780). *The Journal of Portfolio Management*.
