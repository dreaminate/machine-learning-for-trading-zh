# 第 5 章：合成金融数据

本章说明，即使尚未使用任何生成模型，回测也十分脆弱。策略研究具有自适应性，而且只能观察有限的历史路径，因此强劲的样本内结果可能只反映有利的历史和反复搜索。本章据此引出合成数据：它可以把稳健性分析扩展到单条已实现市场路径之外，但任何有用的生成器都必须保留金融数据的 stylized facts（典型事实）。

## 学习目标

* 解释为什么交易研究受历史路径限制，以及自适应搜索和多重检验如何夸大表面回测表现。
* 使用 bootstrap 和随机波动率模型等经典仿真基线，作为合成数据生成的可解释 benchmark。
* 选择与数据结构和下游目标匹配的合成数据方法，包括时间序列和表格金融数据的 learned generators。
* 使用 stylized-fact、依赖结构和任务驱动评估方法诊断生成数据，包括 Train-Synthetic-Test-Real 比较。
* 评估隐私和生成器特定风险，包括泄漏、偏差放大、对生成器过拟合，以及场景新颖性不足。

## 章节结构

### 5.1 量化研究者的困境

本节说明，即使尚未使用任何生成模型，回测也十分脆弱。策略研究具有自适应性，而且只能观察有限的历史路径，因此强劲的样本内结果可能只反映有利的历史和反复搜索。本节据此引出合成数据：它可以把稳健性分析扩展到单条已实现市场路径之外，但任何有用的生成器都必须保留金融数据的 stylized facts。

### 5.2 经典仿真基线

本节为全章建立方法上的约束：不直接跳到深度生成器，而是先介绍 bootstrap、GBM、jump-diffusion、mean reversion、Heston 和 GARCH。这些方法仍是重要基线，因为它们可解释、样本效率高，也更容易验证。它们定义了 learned generator 应在真正重要的诊断维度上超越的 benchmark。

- [`00_classical_simulation`](00_classical_simulation.ipynb)：实现经典金融仿真方法，为后续 learned generative models 提供比较基线。使用 `etfs` 数据。

### 5.3 生成模型分类

本节为后续内容提供概念图谱。它区分 discriminative modeling 与 generative modeling，并把 VAE、GAN、diffusion model 和基于 LLM 的表格生成器视为学习联合分布而不是手工指定分布的不同方法。架构选择的实质，是保留下游用途所需的数据结构。

### 5.4 金融时间序列 GAN

这是本章最具区分度的模型综述。本节从基本对抗训练框架出发，再介绍 TimeGAN、Tail-GAN、Sig-CWGAN 和 GT-GAN 等金融专用变体，说明它们如何分别处理 vanilla GAN 在时间结构、尾部风险、路径保真度或不规则时间戳方面的具体不足。问题不在于哪种 GAN 普遍最好，而在于哪种 inductive bias 与任务及其失效模式匹配。

- [`01_timegan`](01_timegan.ipynb)：实现 TimeGAN（Yoon, Jarrett & van der Schaar, NeurIPS 2019），这是合成金融时间序列生成的基础架构。使用 `multi_stock_data`、`state_dict`、`us_equities` 数据。
- [`02_tailgan_tail_risk`](02_tailgan_tail_risk.ipynb)：实现 Tail-GAN（Cont, Xu, and Zhang 2022），该 GAN 架构使用可微排序来保留合成金融场景中的尾部风险特征（VaR、ES）。使用 `etf_returns`、`etfs`、`state_dict` 数据。
- [`03_sigcwgan_signatures`](03_sigcwgan_signatures.ipynb)：需要 Docker；该 notebook 使用 signatory 和 esig，这些是 x86-only 包，不包含在默认环境中。运行方式：`docker compose --profile py312 run --rm py312 python 05_synthetic_data/03_sigcwgan_signatures.py`。使用 `sp500_log_returns`、`state_dict` 数据。
- [`04_gtgan_irregular`](04_gtgan_irregular.ipynb)：实现一个受 GT-GAN 启发的模型（基于 Jeon et al., NeurIPS 2022），使用 Neural ODEs 处理天然不规则时间戳的时间序列。使用第 3 章 NVDA dollar bars（Databento bar sampling）。

### 5.5 金融时间序列 Diffusion Models

本节把 diffusion model 作为对抗训练之外通常更稳定的有力选择。内容解释 denoising 框架、diffusion 为什么能够拟合金融收益结构、conditional guidance 如何支持 regime-aware stress testing，以及 Diffusion-TS 为什么是顺序金融数据的有用参考设计。它是本章最接近通用 learned generator 的候选方法，但仍需严格验证并与具体用途对齐。

- [`05_diffusion_ts`](05_diffusion_ts.ipynb)：实现 Diffusion-TS（Yuan & Qiao, ICLR 2024），该 diffusion model 把 denoising prediction 分解为 trend（多项式回归）和 seasonal（Fourier basis）成分。这种可解释结构鼓励模型区分缓慢漂移和周期模式，类似经典 STL decomposition，但在 diffusion 框架内端到端学习。

### 5.6 面向结构化金融数据的 LLM

本节把合成数据从收益序列扩展到混合类型金融表格。通过 serialization、GReaT 工作流和 constraint-based postprocessing，说明 LLM 可如何用于信用、客户和基本面数据。LLM 擅长处理异构 schema，但也会带来无效记录、数值保真度和隐私泄漏等新风险。

- [`06_llm_tabular_great`](06_llm_tabular_great.ipynb)：使用真实的 `be-great` 库实现 GReaT（Generate Realistic Tabular Data），用 LLM 生成合成金融表格数据。使用 `etf_tabular_data`、`etfs`、`from_dir` 数据。

### 5.7 Fidelity-Utility-Privacy 框架

这是本章的方法中心。本节强调验证比架构更重要，并围绕 fidelity、utility 和 privacy 组织评估：TSTR（Train-Synthetic-Test-Real）是主要的任务型 benchmark，leakage 或 DP 检查则作为隐私控制。该框架使合成数据从模型实验转变为可以在研究工作流中治理和评估的对象。

- [`07_dp_gan`](07_dp_gan.ipynb)：使用 Opacus（PyTorch 官方 DP 库）演示 Differential Privacy (DP) 在生成模型训练中的应用。notebook 训练一个带正式隐私保证的 GAN，以限制个体记录的信息泄漏。

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 05_synthetic_data/<notebook>.py

# 测试模式（通过 Papermill 使用缩减数据）
uv run pytest tests/test_notebooks.py -v -k "05_synthetic_data"
```

> 运行时间提示（cold-start，无缓存 checkpoint）：
> - `01_timegan`：约 12 分钟，建议 GPU
> - `02_tailgan_tail_risk`：cold start 约 6 分钟；有缓存 checkpoint 时少于 30 秒，建议 GPU
> - `04_gtgan_irregular`：约 6 分钟，建议 GPU
> - `05_diffusion_ts`：约 5 分钟，建议 GPU
> - `06_llm_tabular_great`：约 13 分钟，需要 GPU（distilgpt2 fine-tune）
> - `07_dp_gan`：约 8 分钟，建议 GPU

> `03_sigcwgan_signatures` 需要 `py312` docker profile（signatory/esig 是 x86-only）：
> ```bash
> docker compose --profile py312 run --rm py312 python 05_synthetic_data/03_sigcwgan_signatures.py
> ```
