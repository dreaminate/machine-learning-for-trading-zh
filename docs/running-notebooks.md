<a id="running-notebooks"></a>

# 运行 Notebook

本指南说明如何执行 notebook、使用案例研究，并实验你自己的策略。

---

<a id="two-ways-to-run"></a>

## 两种运行方式

本指南中的每条命令都应在终端中**从仓库根目录**输入，也就是 `git clone` 创建的文件夹。macOS 或 Linux 使用 Terminal，Windows 使用 WSL2 Ubuntu 终端，不要使用 PowerShell。唯一的例外会明确说明：打开 Jupyter 地址需要在浏览器中操作。[开始之前](installation.md#before-you-begin)介绍了如何在各平台打开终端。

<a id="option-a-docker-recommended"></a>

### 方案 A：Docker（推荐）

Docker 通过 Docker Hub 上的预构建镜像，为所有平台提供一致环境。完成[安装](installation.md)后：

```bash
# 拉取镜像（一次性；x86 约 12 GB，ARM64 约 3 GB）
docker compose pull ml4t

# 启动 Jupyter Lab。它会持续运行并在此打印日志，请保持运行。
docker compose up ml4t

# 不通过 Jupyter，直接运行 Notebook
docker compose run --rm ml4t python 11_ml_pipeline/01_ols_inference.py

# 使用 GPU 运行（深度学习章节）
docker compose --profile gpu run --rm ml4t-gpu python 13_dl_time_series/01_core_architectures.py
```

在 `docker compose up ml4t` 运行期间，用浏览器打开 **http://localhost:8888**；这是浏览器地址，不应输入终端。Windows 用户应在常用的 Windows 浏览器中打开它，即使命令是在 Ubuntu 内运行的；WSL2 会转发 `localhost`。

Docker 覆盖 27 章和 9 个案例研究中的**全部** Notebook，不过其中少部分需要 `py312`、`benchmark` 或 `rapids` 等非默认 profile。

<a id="option-b-local-with-uv-advanced"></a>

### 方案 B：本地 uv（进阶）

[uv](https://docs.astral.sh/uv/) 是一个快速 Python 包管理器，会自动处理虚拟环境。本地安装可覆盖约 90% 的 notebook；少数仍需要 Docker：

| 仅支持 Docker 的 Notebook | 原因 | 镜像 |
|----------------------|--------|-------|
| Ch05 `03_sigcwgan_signatures` | signatory（没有 Python 3.14 wheel） | py312 |
| Ch09 `06_path_signatures` | signatory、esig（没有 Python 3.14 wheel） | py312 |
| Ch10 `01_word2vec`, `02_asset_embeddings`, `03_sentiment_evolution` | gensim（没有 Python 3.14 wheel） | py312 |
| Ch12 `10_shap_nlp_sentiment` | Python 3.14 上的 torch CUDA 缺陷 + shap | py312 |
| Ch14 `06_conditional_autoencoder` | Python 3.14 上的 torch CUDA 缺陷 + shap | py312 |
| Ch15 `06_fed_announcement_bsts` | tfcausalimpact（TFP BSTS，独立的 `/opt/bsts/bin/python`） | py312 |
| Ch02 `21_storage_benchmark_database` | 需要 benchmark 镜像和数据库服务 | benchmark |
| Ch12 `02_gbm_comparison`（GPU 部分） | RAPIDS cuML、LightGBM CUDA | rapids |

```bash
# 安装 uv（如果尚未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh
# 安装程序将 uv 放在 ~/.local/bin，当前 shell 尚不知道这个位置。
# 现在加载，否则下方的 `uv sync` 会报 "uv: command not found"：
source $HOME/.local/bin/env        # sh、bash、zsh；fish 使用 env.fish

# 克隆仓库
git clone https://github.com/dreaminate/machine-learning-for-trading-zh.git machine-learning-for-trading
cd machine-learning-for-trading

# 复制环境模板。默认值可以直接使用，开始时无需修改。
# 等章节要求提供 API 密钥时，再回来修改。
cp .env.example .env

# 安装全部依赖。其中十二个从源码编译，因此必须预先安装 C/C++ 编译器
# 和 Python 头文件，参见 docs/installation.md 中的“两种方案的前置要求”。
uv sync

# 运行 notebook
uv run python 11_ml_pipeline/01_ols_inference.py

# 或从仓库根目录启动 Jupyter Lab，并打开它打印的 URL
ML4T_DATA_PATH="${ML4T_DATA_PATH:-$PWD/data}" uv run jupyter lab
```

本地 Jupyter Lab 每次启动都会生成访问令牌，并打印包含令牌的地址：

```
http://localhost:8888/lab?token=ef2600091d6010aa5e7f044172907ebf893f16f5d1aaa851
```

请打开完整地址，而非只打开 `http://localhost:8888`，后者只会显示令牌输入提示。Windows 上的服务器在 WSL2 内运行，不会自动打开浏览器，因此请把 URL 复制到常用的 Windows 浏览器中；WSL2 会转发 `localhost`。

`uv sync` 会安装 Jupyter Lab，无需单独安装。`ML4T_DATA_PATH` 前缀为数据加载器提供绝对路径：Jupyter 会以各 Notebook 所在的章节文件夹作为工作目录；如果不设置，加载器就会搜索 `01_process_is_edge/data/…`，并报告数据缺失。上述写法会保留你已导出的变量值，仅在尚未设置时使用仓库自身的 `data/`。如果数据集放在其他位置，请在 shell 配置文件中导出该路径；只在 `.env` 中设置不够，因为 `uv run` 不会读取 `.env`。

**本地安装的平台说明：**
- 需要 **Python 3.14+**
- **GPU**：安装 NVIDIA 驱动后，PyTorch 会自动检测 CUDA
- **Apple Silicon**：多数包提供原生 ARM64 wheel；上述 py312 Notebook 无法在 ARM64 上运行，请改为阅读已经预先执行的 `.ipynb` 文件

---

<a id="your-first-notebook"></a>

## 第一个 Notebook

Jupyter Lab 启动后，在浏览器中打开它：Docker 方案运行 `docker compose up ml4t` 后访问 **http://localhost:8888**；本地方案从仓库根目录运行 `ML4T_DATA_PATH="${ML4T_DATA_PATH:-$PWD/data}" uv run jupyter lab` 后，打开服务器打印的带令牌 URL。仓库文件树会显示在左侧。Windows 用户应在 WSL2 Ubuntu 终端中启动，再在常用的 Windows 浏览器中打开地址。

1. 在左侧文件浏览器中打开章节文件夹，例如 `01_process_is_edge`，**双击** `.ipynb` 文件即可打开。
2. 按 **Shift+Enter** 运行选中的单元，运行后会移到下一个单元；或使用菜单 **Run → Run All Cells** 运行整个 Notebook。
3. 如果某一步要求运行 shell 命令，例如下载数据，请在 Jupyter Lab *内部*打开终端：**File → New → Terminal**。这个终端已位于容器内的仓库根目录，所需组件也已安装。Docker 用户应在这里运行本指南展示的 `python …` 命令，直接输入 `python …`，去掉 `uv run` 前缀，因为容器中没有 `uv`。

Docker 工作流**不需要**另开一个终端窗口；以下命令就在 Jupyter Lab 的终端面板中运行。

**多数 Notebook 需要事先下载数据，打开 Notebook 不会自动下载。** 缺少数据集时，Notebook 会报 `DataNotFoundError` 并停止，错误中会给出该数据集的下载命令。请先下载免费数据集，批量下载命令见下方[数据要求](#data-requirements)；无论在 Jupyter Lab 终端还是自己的终端中，使用的都是该命令。

---

<a id="notebook-format"></a>

## Notebook 格式

Notebook 使用 **Jupytext percent format**：`.py` 文件是唯一编辑源，`.ipynb` 由它生成。

```
11_ml_pipeline/
  01_ols_inference.py      # 源文件（编辑它）
  01_ols_inference.ipynb   # 生成文件（在 Jupyter 中查看）
```

**查看**：在 Jupyter Lab、VS Code 或 GitHub 上打开 `.ipynb` 文件（含渲染输出）。

**运行**：从仓库根目录执行 `.py` 文件：

```bash
uv run python 11_ml_pipeline/01_ols_inference.py
# 或
docker compose run --rm ml4t python 11_ml_pipeline/01_ols_inference.py
```

**重要**：从仓库根目录运行 `.py` Notebook。数据加载器相对于工作目录解析 `data/`，因此从章节文件夹运行时，即使已经下载数据，也会报告数据集缺失。将 `ML4T_DATA_PATH` 设置为绝对路径可以解除这个限制，这也是上述 Jupyter Lab 命令设置它的原因。

**在桌面环境中运行 `.py` 会打开绘图窗口，并等待你关闭。** 只要显示设备可用，Matplotlib 就会选择交互式后端，`plt.show()` 随后会一直阻塞，直到窗口关闭，因此命令看起来像在中途无提示地卡住了。关闭每个窗口即可继续；也可按下方[无界面执行](#headless-execution)的方式运行，完全不打开窗口：

```bash
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 01_process_is_edge/factor_regimes.py
```

这不影响 Jupyter Lab，因为图形直接显示在 Notebook 中；也不影响 Docker 方案，因为容器没有显示设备，会自行选择非交互式后端。

---

<a id="chapter-notebooks"></a>

## 章节 Notebook

每个章节目录包含演示书中概念的教学 notebook：

```
07_defining_the_learning_task/
  01_data_preprocessing.py       # Notebook（Jupytext 源码）
  01_data_preprocessing.ipynb    # Notebook（Jupyter，含输出）
  02_label_methods.py
  ...
  README.md                      # 章节总览和 notebook 指南
```

这些 notebook 是自包含的。你可以在同一章内按顺序运行，也可以跳到任何感兴趣的 notebook；多数章节 notebook 只依赖已下载数据，不依赖其他 notebook。

---

<a id="case-study-notebooks"></a>

## 案例研究 Notebook

每个案例研究都把**同一套端到端研究工作流**应用于不同市场：ETF、加密资产永续合约、日内股票、期权、外汇、期货和股票因子面板。每个案例都是一条**流水线**：各阶段写出产物（标签、特征、预测、回测），供后续阶段使用。这些阶段已编程实现，也可扩展，但可以按研究过程来阅读：从头到尾运行，或打开任意阶段、修改后从那里重新运行。

<a id="the-workflow"></a>

### 工作流

每个案例研究都遵循相同的阶段顺序，并且**每个阶段对应一个图书章节**。不同案例研究的阶段*编号*有所不同，因为各市场采用的模型家族阶段不同（深度学习架构的数量不同，以及是否适用潜在因子模型），但阶段顺序处处相同：

| 阶段 | 章节 | 功能 |
|-------|---------|------|
| 可行性 | Ch6 | 资产池广度、各时点的纳入资格、期限与成本的可行性、walk-forward 设置 |
| 标签 | Ch7 | 前瞻收益与分类标签，配合 walk-forward 切分 |
| 金融特征 | Ch8 | 动量、波动率、carry 和横截面排序特征 |
| 基于模型的特征 | Ch9 | 来自 walk-forward 拟合的 ARIMA、GARCH、HMM 和频谱特征 |
| 评估 | Ch7-Ch9 | 全部工程特征的特征-标签 IC 诊断 |
| 线性模型 | Ch11 | 每个后续模型都必须超越的 Ridge / LASSO / ElasticNet 基线 |
| 梯度提升 | Ch12 | 使用 Optuna 调参的 LightGBM |
| 表格深度学习 | Ch12 | TabM / TabPFN 表格深度学习 |
| 序列深度学习 | Ch13 | LSTM、TCN、TSMixer、PatchTST（架构随市场而变） |
| 潜在因子 | Ch14 | PCA、IPCA、自编码器、SDF（适用时） |
| 因果 DML | Ch15 | Double ML：信号导致了收益，还是反映混杂因素？ |
| 模型分析 | Ch11-Ch15 | 跨模型家族 IC 比较、折间稳定性、检查点敏感性 |
| 回测 | Ch16 | 策略仿真，以等权基准进行证伪检验 |
| 组合构建 | Ch17 | 评分加权、风险平价、逆波动率、MVO、HRP、conformal allocation |
| 成本 | Ch18 | 交易成本对策略优势的影响 |
| 风险管理 | Ch19 | 头寸层面的止损、移动止损、按时间退出 |
| 策略分析 | Ch20 | 端到端评估：IC、Sharpe、成本下的存续表现、留出集 |

每个案例研究自己的 `README.md` 会列出具体阶段文件及其对应关系。要查看某个案例研究的阶段文件，可执行：

```bash
ls case_studies/etfs/        # 01_feasibility_analysis.py … 20_strategy_analysis.py
```

<a id="running-a-case-study-end-to-end"></a>

### 端到端运行案例研究

从仓库根目录按顺序运行各阶段。以 ETF 案例研究（阶段 `01`-`18`）为例：

```bash
# 定义、打标签、构造特征、评估（Ch6-Ch9）
uv run python case_studies/etfs/01_feasibility_analysis.py
uv run python case_studies/etfs/02_labels.py
uv run python case_studies/etfs/03_financial_features.py
uv run python case_studies/etfs/04_model_based_features.py
uv run python case_studies/etfs/05_evaluation.py

# 训练模型家族，可以运行任意或全部（Ch11-Ch15）
uv run python case_studies/etfs/06_linear.py
uv run python case_studies/etfs/07_gbm.py
# … 08_tabular_dl, 09_dl_lstm, 10_dl_tsmixer, 11_latent_factors, 12_causal_dml
uv run python case_studies/etfs/13_model_analysis.py

# 构建策略：回测、组合、成本、风险、综合（Ch16-Ch20）
uv run python case_studies/etfs/14_backtest.py
uv run python case_studies/etfs/15_portfolio_management.py
uv run python case_studies/etfs/16_risk_management.py
uv run python case_studies/etfs/17_costs.py
uv run python case_studies/etfs/18_holdout_predictions.py
uv run python case_studies/etfs/19_holdout_backtest.py
uv run python case_studies/etfs/20_strategy_analysis.py
```

每个阶段都会检查自己需要的产物；如果缺失，会告诉你应先运行哪个早期阶段，因此可以从中途继续。

<a id="how-a-case-study-is-configured"></a>

### 如何配置案例研究

超参数网格和策略常量并不写在阶段文件中。每个阶段在运行时从三层配置读取它们：

| 文件 | 声明内容 |
|---|---|
| `case_studies/{cs}/config/setup.yaml` | 交易问题：资产池、决策频率、执行默认值、成本、标签、walk-forward 切分，以及第 16-19 章的扫描网格 |
| `case_studies/{cs}/config/training/{label}.yaml` | 训练菜单：按模型家族，指定该标签运行哪些命名模型配置 |
| `case_studies/config/{model_type}/{name}.yaml` | 预设：某一配置名称所对应的超参数，在各案例研究之间共享 |

[`case_studies/RUN_LOG.md`](../case_studies/RUN_LOG.md#configuration-flow)记录了这些层次，以及配置如何转化为基于内容寻址的哈希。下方[开展实验](#experimenting-without-changing-the-release-baseline)一节给出对应的实践方法：某种改动应编辑哪个文件，以及如何在不改动发布基线的情况下运行。

<a id="the-run-log"></a>

### 运行日志

每次模型训练、预测集、因果效应估计和回测，都记录在对应案例研究的**运行日志**（`run_log/`）中。SQLite 登记数据库 `run_log/registry.db` 是书中各项指标的统一记录来源，包括 IC、Sharpe 比率和回撤等。

数据结构和查询 API 见 [`case_studies/RUN_LOG.md`](../case_studies/RUN_LOG.md)。

<a id="pre-computed-results-download-artifacts"></a>

### 预计算结果（下载产物）

从头到尾运行一个案例研究可能需要数小时或数天。产物发布包提供了全部九个案例研究完整的已登记运行日志。每个案例均可单独下载，因此可以只获取需要的内容；建议从本书跟踪最详细的 `etfs`（33 MB）开始。

| 案例研究 | 下载大小 |
|---|---:|
| `etfs` | 33 MB |
| `cme_futures` | 37 MB |
| `fx_pairs` | 41 MB |
| `sp500_options` | 42 MB |
| `crypto_perps_funding` | 43 MB |
| `sp500_equity_option_analytics` | 44 MB |
| `us_firm_characteristics` | 56 MB |
| `nasdaq100_microstructure` | 1.1 GB |
| `us_equities_panel` | 1.6 GB |

最后两个较大，因为它们是横截面较宽的高频面板；单个 NASDAQ 分钟 bar 预测集就约为 80 MB。它们的产物数量与其他案例相当。

```bash
# 下载全部九个案例研究的产物（总计约 3.1 GB）
uv run python scripts/download_artifacts.py

# 下载单个案例研究
uv run python scripts/download_artifacts.py --cs etfs

# 查看已安装内容
uv run python scripts/download_artifacts.py --list
```

下载器会先验证归档及其中的每个文件，再以原子操作安装到 `case_studies/{cs}/run_log/`。下载中断或文件损坏都不会改变已有运行日志。安装后的基线为只读，包含：

- **`registry.db`**：已接受的指标和来源记录数据库
- **训练产物**：已登记的规格、系数、提升模型、检查点和曲线
- **预测**：注册表所引用的全部已存储验证集与留出集预测
- **回测**：该次运行产生并登记的全部收益、交易、权重和配置文件
- **发布元数据**：来源身份、范围记录和逐文件校验和

有了这些产物，你可以：

1. **立即浏览结果**：分析 Notebook 直接加载指标和已存储产物。
2. **追溯结果**：注册表哈希可定位到下游使用的确切预测和回测文件。
3. **选择性复现**：在隔离实验中重新运行选定模型，而非重新训练整轮参数扫描。
4. **安全比较**：从已发布运行日志出发，不修改下载的基线。

单独的维护者归档还保存了历史注册表备份和过时缓存。这些文件不是读者所需的输入，因此不包含在发布包中。

<a id="why-a-fresh-run-may-not-match-the-published-numbers-exactly"></a>

### 为什么重新运行的数字可能与已发布值不完全一致

已发布产物是一个快照，记录了图书付印时流水线产生的结果。自行重新运行某个阶段时，应预期结果与存储值之间存在细微差异。

- **代码持续改进。** 仓库在图书出版后仍会维护，Notebook 会不断纳入缺陷修复和改进。快照之后的修复会改变新运行得到的数字，而发布的注册表不会每次都重新生成。
- **硬件和程序库存在差异。** GPU 训练无法保证逐比特复现，程序库版本、BLAS 后端，以及 CPU 与 GPU 执行的差别，都会对结果产生细微影响。
- **市场数据会修订。** 数据提供方会修订历史记录，今天下载的数据可能与发布结果所依据的数据并非逐字节相同。

这类差异通常足够小，不会改变结论。本书的论证依赖结果的*整体形态*：哪些模型家族有效，筛选流程会在多大程度上削减表面绩效，以及成本在哪些地方产生影响；而非某个精确到三位小数的 Sharpe 比率。应将已发布数字视为参考运行结果，而非每次重跑都必须匹配的值。

如果重新运行产生的差异大到足以改变结论，而不只是小数位，就值得提交 issue 报告。

---

<a id="experimenting-without-changing-the-release-baseline"></a>

## 在不改动发布基线的情况下开展实验

修改配置或运行训练、回测阶段之前，先为已安装产物创建可写副本。产物包只安装注册表（`run_log/`），因此应先生成模型阶段所需的建模数据集（`features/`、`labels/`），再创建实验，并在实验中运行修改后的阶段：

```bash
# 1. 生成模型 Notebook 所需的建模数据集（将 features/ 和 labels/ 写入案例研究目录；
#    已有的内容可跳过）。
uv run python case_studies/etfs/02_labels.py
uv run python case_studies/etfs/03_financial_features.py
uv run python case_studies/etfs/04_model_based_features.py

# 2. 将已安装产物和配置制作成可写实验快照。
uv run python scripts/create_experiment.py \
  --cs etfs \
  --output /tmp/ml4t-etf-experiment

# 3. 在实验中修改配置（见下文），然后针对该实验运行相应阶段。
ML4T_OUTPUT_DIR=/tmp/ml4t-etf-experiment \
  uv run python case_studies/etfs/07_gbm.py
```

设置命令会将所有可用的已生成前置产物，**以及案例研究的 `config/` 目录树**复制到实验中，将发布标记改为基线标记，并且只让副本可写。`ML4T_OUTPUT_DIR` 会将配置读取和新增注册表记录都定向到 `/tmp/ml4t-etf-experiment/`，因此你是在**实验内部**修改配置，已下载的发布包保持不变。配置应在实验中修改，而非在模型 Notebook 中修改；Notebook 内没有超参数网格，而是读取下述配置系统。

<a id="try-different-model-hyperparameters"></a>

### 尝试不同模型超参数

GBM 网格并不是 `07_gbm.py` 内的 `PARAM_GRID`，而是 `config/training/{label}.yaml` 中 `gbm:` 键下的预设名称列表；每个名称都对应 `case_studies/config/lgb/{name}.yaml` 中的预设文件，其中保存实际 LightGBM 参数。要修改网格，请**在实验中**编辑这些文件：

```bash
# 从网格中添加或删除配置（`gbm:` 下每行一个预设名称）：
$EDITOR /tmp/ml4t-etf-experiment/etfs/config/training/fwd_ret_21d.yaml

# 修改某个预设的超参数，或添加新预设文件：
$EDITOR /tmp/ml4t-etf-experiment/config/lgb/leaves_63_mse.yaml

# 如果没有支持 CUDA 的 LightGBM 构建，则在 CPU 上运行
# （在实验的 setup.yaml 中设置 modeling.gbm.device: cpu）：
$EDITOR /tmp/ml4t-etf-experiment/etfs/config/setup.yaml

ML4T_OUTPUT_DIR=/tmp/ml4t-etf-experiment \
  uv run python case_studies/etfs/07_gbm.py
```

尚未出现在复制后注册表中的每个配置都会进行训练，并在其中获得唯一哈希；分析 Notebook 会自动读取注册表中的全部哈希。

这两类文件驱动**所有**模型家族，而不只是 GBM。每个阶段读取自身家族键下的列表，并在共享预设目录中解析各名称。列表中哪些预设会实际运行，各阶段并不一致，因此添加预设之前请先检查最后一列：

| `config/training/{label}.yaml` 中的家族键 | 预设所在目录 | 读取它的 ETF 阶段 | 实际运行的预设 |
|---|---|---|---|
| `linear` | `config/{ols,ridge,lasso,elastic_net,logistic}/` | `06_linear.py` | 全部 |
| `gbm` | `config/lgb/` | `07_gbm.py` | 全部 |
| `tabular_dl` | `config/tabm/` | `08_tabular_dl.py` | 全部 |
| `deep_learning` | `config/{lstm,tcn,tsmixer,nlinear,patchtst,nbeats}/` | `09_dl_lstm.py`, `10_dl_tsmixer.py` | 仅运行 `params.architecture` 与阶段自身架构（`lstm`、`tsmixer`）一致的预设；其余会被丢弃，因此 ETF 案例不会运行 `tcn`、`nlinear`、`patchtst` 或 `nbeats` |
| `latent_factors` | `config/{pca,ipca,cae,sae,sdf}/` | `11a_pca.py` … `11e_supervised_autoencoder.py` | 每个 Notebook 运行一个，各自要求固定的模型名称。`11_latent_factors.py` 是报告已登记结果的索引，不是训练阶段 |
| `causal_dml` | `config/dml/` | `12_causal_dml.py` | 仅运行列表中的第一个 |

**某些阶段会覆盖读取的预设。** 当 Notebook 常量优先时，应修改该常量，而不是预设：

| 阶段 | 忽略预设中的 | 改用 |
|---|---|---|
| `09_dl_lstm.py`, `10_dl_tsmixer.py` | `n_epochs`, `batch_size`, `params.lookback` | 阶段中的 `N_EPOCHS`、`BATCH_SIZE`、`LOOKBACK` |
| `08_tabular_dl.py` | `n_epochs`, `batch_size` | 阶段中的 `N_EPOCHS`、`BATCH_SIZE` |
| `11c_conditional_autoencoder.py`, `11e_supervised_autoencoder.py` | `n_epochs` | 阶段中的 `N_EPOCHS = 50` |
| `12_causal_dml.py` | `n_folds`, `n_placebo`, `max_samples`, `seed` | 阶段的参数单元 |
| CPU 上的 `07_gbm.py` | `params.seed` | 在 `case_studies/utils/gbm.py` 中应用的运行时随机种子 |

其他潜在因子阶段不受影响：PCA 和 IPCA 没有 epoch 设置，SDF 预设声明的 `n_epochs_unc`、`n_epochs_moment` 和 `n_epochs_cond` 会由阶段原样传递。

最后一项在阶段文件下一层应用，因此仅阅读 `07_gbm.py` 看不到它。上述清单列的是已经发现的情况，并不保证完整；这种优先级关系是已知缺陷，而非设计选择，已登记为后续版本的待处理问题。如果修改似乎没有作用，请检查阶段是否在 `load_configs` 之后重新赋值了对应键。

**添加新预设。** 将 YAML 文件放入对应模型类型的目录，并在菜单中列出其不带扩展名的文件名即可，无需其他操作：`family` 和 `library` 来自目录名称，因此 `config/lgb/` 中的文件按结构就对应一次 LightGBM 运行。

```bash
cp /tmp/ml4t-etf-experiment/config/lgb/leaves_63_mse.yaml \
   /tmp/ml4t-etf-experiment/config/lgb/leaves_127_mse.yaml
$EDITOR /tmp/ml4t-etf-experiment/config/lgb/leaves_127_mse.yaml   # num_leaves: 127
$EDITOR /tmp/ml4t-etf-experiment/etfs/config/training/fwd_ret_21d.yaml   # 添加：- leaves_127_mse
```

**什么会产生新哈希。** 一次运行由其解析后规格的哈希标识。因此，注册表尚未见过的配置会训练，并以新哈希登记；重新运行未变动的配置则复用已存储结果。这样，实验可以将你的变体与已发布变体一同累积，并保持可比性。需要注意两点：阶段从不分派的预设不会产生任何哈希，因为根本没有运行；哈希是缓存键，而非实际训练情况的记录，因此不能用“出现了新哈希”来确认覆盖值已传入模型。确切的哈希输入见 [`case_studies/RUN_LOG.md`](../case_studies/RUN_LOG.md#configuration-flow)。

<a id="try-a-different-backtest-configuration"></a>

### 尝试不同的回测配置

交易成本和筛选范围位于实验的 `etfs/config/setup.yaml` 中，而非 `14_backtest.py` 的变量中；两者都可以在已有预测集上安全调整：

- `costs.*`：交易成本模型，包括按股收取的费用和价差。
- `backtest.sweep.top_n_predictions`：每个阶段保留多少模型配置。

`decision.cadence` 也在该文件中，但调整它需要额外一步。无需重新训练：回测会将该决策频率应用于现有预测，并以新哈希登记结果。不过，用于稀疏化决策日期、避免持有期重叠的 `labels.rebalance_step` 依赖决策频率，而且属于[下文](#declarations-that-always-come-from-the-repository)所列、固定从仓库读取的声明。请同时在那里设置兼容值，否则它就与新的决策频率不符。

`14_backtest.py` 的参数单元提供运行范围控制项：`TOP_K`、`MAX_SYMBOLS`、`TOP_N_PREDICTIONS` 和 `FORCE_REBACKTEST`。它们限定回测哪些内容，而不定义策略的经济参数。此 Notebook 始终在**验证集**上回测，即参数扫描用于选择配置的数据划分；留出的测试集只在分析阶段对选出的最优方案评估一次，不在此处评估，因此不要改用 `SPLIT` 变量来回测留出集。

```bash
$EDITOR /tmp/ml4t-etf-experiment/etfs/config/setup.yaml   # 编辑 costs / backtest.sweep

ML4T_OUTPUT_DIR=/tmp/ml4t-etf-experiment \
  uv run python case_studies/etfs/14_backtest.py
```

<a id="compare-your-experiments"></a>

### 比较你的实验

用相同的输出根目录运行分析 Notebook，使其读取复制后的注册表：

```bash
ML4T_OUTPUT_DIR=/tmp/ml4t-etf-experiment \
  uv run python case_studies/etfs/20_strategy_analysis.py
```

<a id="declarations-that-always-come-from-the-repository"></a>

### 始终从仓库读取的声明

下列四个 `setup.yaml` 条目是方法论声明，而非可调参数。即使 `ML4T_OUTPUT_DIR` 指向实验，它们仍从仓库副本读取，因此在实验中修改没有作用。保持它们不变，才是预期用法。如果确实在仓库中修改了某一项，请从空的 `run_log/` 开始：这四项都不会进入 `backtest_hash`，因此旧值下计算的记录会保留原哈希并被复用，在无提示的情况下将两套方法混入同一个注册表。最后列出的 `config/backtest/base.yaml` 与它们不同。

- `labels.rebalance_step`：一笔交易向后跨越多少个计划时点，以避免持有期重叠。它由决策频率和标签期限决定，因此按标签声明，而非在运行时推断。
- `labels.classification_eval_label`：回测需要经济意义上的盈亏时，用于替代分类目标的连续收益值，仅适用于分类案例研究。
- `universe.cost_feasible`：`cost_feasible` 资产池筛选器使用的、按数据划分冻结的标的列表。它是 `case_studies/nasdaq100_microstructure/_build_cost_feasible_universe.py` 已提交的*结果*，严格使用各窗口之前的数据统计，因此没有前视信息。
- `backtest.sweep.htm_cost_cascade.liquid_quantile`：为 `liquid` 资产池筛选器定义最窄价差子集的分位数。**应将其视为固定的 0.20。** 读取它的代码并不一致：共享运行时筛选器使用仓库值，第 18 章级联 Notebook 读取会随实验路径变化的值，因此在实验中修改只会改变其*报告*内容；另有两个 `sp500_options` 阶段先按硬编码的 0.20 预筛选，所以配置更大的值也无法扩大样本组。要让它成为真正可调的参数，必须让所有读取方都使用同一个纳入哈希的值。
- `config/backtest/base.yaml`：引擎层面的回测预设，也是上述规则的例外。应将它视为只读。其引擎字段*会*进入 `backtest_config` 的哈希，因此在仓库中修改会产生新哈希，而非静默复用旧记录。它也只有一部分固定来自仓库：引擎使用仓库副本，价格加载器却会查看实验副本，以决定是否加载买卖报价列，因此在实验中修改可能改变加载的数据，甚至导致加载失败，却不改变引擎实际运行的配置。

---

<a id="data-requirements"></a>

## 数据要求

Notebook 需要已下载的数据集。完整数据指南见 [`data/README.md`](../data/README.md)。

**免费数据快速开始：**

```bash
# 本地 uv 环境：
uv run python data/etfs/market/download.py       # ETF 数据（Yahoo Finance，无需 API 密钥）
uv run python data/download_all.py --free-only   # 全部免费数据集
```

**Docker 用户：** 在 Jupyter Lab 终端（**File → New → Terminal**）中运行*相同*命令，但去掉 `uv run` 前缀；Docker 方案不使用宿主机 Python：

```bash
python data/etfs/market/download.py
python data/download_all.py --free-only
```

<a id="two-env-lines-you-will-meet-before-any-api-key"></a>

### 使用任何 API 密钥之前会遇到的两项 `.env` 设置

这两项都不是密钥，也都不收费，但为空时都会使 Notebook 停止运行，而安装流程中没有提及它们。

- **`EDGAR_IDENTITY`**：你自己的姓名和电子邮件，例如 `EDGAR_IDENTITY=Jane Doe jane@example.org`。SEC 要求每个 EDGAR 请求提供真实的 `User-Agent`，并会拦截占位邮箱地址，因此无需注册。三个 Notebook 会实时调用 EDGAR，未设置时会拒绝运行：Ch04 的 `02_sec_filing_explorer` 和 `14_text_data_extraction`，以及 Ch22 的 `01_sec_filing_pipeline`；`form4_download.py` 和 `filings_download.py` 脚本也是如此。其他使用 SEC 衍生数据的 Notebook 均读取已提交快照，不需要额外设置。
- **`ML4T_DATA_PATH`**：保持注释状态。默认使用本仓库自身的 `data/` 文件夹，这对每章都适用。只有将数据集放在另一块磁盘上时才需设置。

本地方案中，修改 `.env` 会在下次重启内核时生效（**Kernel → Restart Kernel**，因为 `.env` 只在内核启动时读取一次）。Docker 方案中，Compose 在创建容器时读取 `.env`，因此应停止 Jupyter Lab，在运行它的终端中按 `Ctrl-C`，然后再次运行 `docker compose up ml4t`。**`docker compose restart` 不够**：已经验证，它只会使用创建时的环境重新启动已有容器，旧值依然保留。

有些数据集确实需要 API 密钥，也在 `.env` 中设置：
- **OANDA**（外汇货币对）：从 [oanda.com](https://www.oanda.com/) 获取免费 API 密钥
- **NASDAQ Data Link**（美国股票）：从 [data.nasdaq.com](https://data.nasdaq.com/) 获取免费 API 密钥
- **Databento**（CME 期货）：[databento.com](https://databento.com/) 提供 $125 免费注册额度

**AlgoSeek**（NASDAQ-100 分钟 bars、S&P 500 期权链、NASDAQ-100 TAQ 逐笔数据）无需密钥，也无需账号。从 [algoseek.com/ml-for-trading](https://algoseek.com/ml-for-trading/) 下载归档；两个大数据集需要转换一次，逐笔数据只需解压，参见 [AlgoSeek 数据集](../data/README.md#algoseek-datasets)。本书使用的第四个 AlgoSeek 数据集，即 S&P 500 日频 bars，随本仓库分发，无需下载或配置。

---

<a id="accelerated-execution-with-papermill"></a>

## 使用 Papermill 加速执行

每个 Notebook 都有一个**参数单元**（`# %% tags=["parameters"]`），其中保存生产默认值，也就是本书使用的值。[Papermill](https://papermill.readthedocs.io/) 可以注入覆盖值，缩小数据范围、训练 epoch 数或资产池规模，使 Notebook 在几分钟内完成，而非数小时。

<a id="how-it-works"></a>

### 工作方式

1. 参数单元定义生产值：

   ```python
   # %% tags=["parameters"]
   MAX_SYMBOLS = 0      # 0 表示使用全部标的（生产默认值）
   N_EPOCHS = 500
   START_DATE = "2006-01-01"
   ```

2. Papermill 在带标签的单元后创建一个*注入单元*，覆盖选定值：

   ```python
   # 由 Papermill 注入
   MAX_SYMBOLS = 15     # 缩小样本以加快执行
   N_EPOCHS = 2
   ```

3. Notebook 代码只看到最终覆盖后的值。**始终运行同一代码路径**，没有 `if TEST:` 分支。

<a id="running-a-single-notebook-with-overrides"></a>

### 使用覆盖值运行单个 Notebook

```bash
# 使用缩减后的参数运行（输出写入 /dev/null）
uv run papermill 11_ml_pipeline/01_ols_inference.ipynb /dev/null \
    --cwd . -k python3 \
    -p MAX_SYMBOLS 15 \
    -p N_EPOCHS 2

# 或保存执行后的 Notebook
uv run papermill 11_ml_pipeline/01_ols_inference.ipynb /tmp/executed.ipynb \
    --cwd . -k python3 \
    -p MAX_SYMBOLS 15
```

`--cwd .` 指定 Notebook 执行时所在的目录。请保留它，并从仓库根目录运行命令：数据加载器相对于工作目录解析 `data/`，在其他位置运行就会报告数据集缺失。

<a id="running-via-pytest-recommended"></a>

### 通过 pytest 运行（推荐）

测试套件从 `tests/overrides.yaml` 读取每个 notebook 的覆盖值，并通过 Papermill 使用合适的参数缩减运行：

```bash
# 运行某一章的全部 notebook
uv run pytest tests/test_chapter_notebooks.py -v -k "11_ml_pipeline"

# 运行特定 notebook
uv run pytest tests/test_chapter_notebooks.py -v -k "01_ols_inference"

# 运行 ETFs 案例研究的全部 notebook
uv run pytest tests/test_chapter_notebooks.py -v -k "etfs"

# 运行全部（缩减参数下约 2 小时）
uv run pytest tests/test_chapter_notebooks.py -v
```

<a id="override-configuration"></a>

### 覆盖配置

测试参数覆盖定义在 `tests/overrides.yaml` 中，以 Notebook 路径作为键：

```yaml
# 示例条目
11_ml_pipeline/01_ols_inference:
  timeout: 300
  parameters:
    MAX_SYMBOLS: 10
    MAX_TRAIN_ROWS: 5000

case_studies/etfs/07_gbm:
  timeout: 180
  parameters:
    MAX_FOLDS: 2
    MAX_SYMBOLS: 5
```

Papermill 将这些值注入紧接 Notebook 的 `# %% tags=["parameters"]` 单元之后的单元。因此，每个名称都必须在后续代码中被读取，并且在读取之前不能被重新赋值。否则，它就是一个未使用的变量，或其值在使用前已被丢弃。`tests/test_pm_helpers.py` 会拒绝不满足任一条件的名称，因此参数名拼错或重命名后，构建会失败，而不会在无提示的情况下按完整规模运行 Notebook。

**根据自己的机器定制**：将 `tests/overrides.yaml` 复制为 `tests/overrides.local.yaml`（已被 Git 忽略），再调整超时或参数值。测试运行器会优先检查本地文件。

<a id="output-isolation"></a>

### 输出隔离

设置环境变量 `ML4T_OUTPUT_DIR` 后，Notebook 输出**以及模型和参数扫描配置的读取**都会重定向到该目录，`pytest` 会自动设置此变量。这能防止测试运行覆盖已训练模型或回测结果等生产产物。由于配置读取也被重定向，目标目录必须包含案例研究的配置：`pytest` 会自动填入，手动运行则使用 `create_experiment.py` 构建隔离副本。要实际针对隔离目录运行某个阶段，包括先生成模型阶段需要的 `features/`／`labels/`，请按上方[在不改动发布基线的情况下开展实验](#experimenting-without-changing-the-release-baseline)中的可运行步骤操作；仅手动将 `ML4T_OUTPUT_DIR` 指向空目录会失败，因为那里缺少被重定向的配置和建模数据集。

---

<a id="headless-execution"></a>

## 无界面执行

在没有显示设备的环境中运行 Notebook，例如服务器或 CI，需要设置两个渲染器变量，并从仓库根目录运行 `.py`：

```bash
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 11_ml_pipeline/01_ols_inference.py
```

---

<a id="troubleshooting"></a>

## 故障排除

### "No module named 'utils'"

你正在从子目录运行。始终从仓库根目录运行：

```bash
# 错误
cd 11_ml_pipeline && python 01_ols_inference.py

# 正确
uv run python 11_ml_pipeline/01_ols_inference.py
```

### "EDGAR_IDENTITY environment variable is not set"

在仓库根目录 `.env` 的 `EDGAR_IDENTITY=` 一行填写你自己的姓名和电子邮件。它不是 API 密钥，也无需注册；SEC 只是要求真实的 `User-Agent`，并会拦截占位邮箱地址。哪些 Notebook 需要此设置、修改何时生效，参见[使用任何 API 密钥之前会遇到的两项 `.env` 设置](#two-env-lines-you-will-meet-before-any-api-key)。

<a id="datanotfounderror-naming-a-dataset"></a>

### "DataNotFoundError" 指出了某个数据集

数据集尚未下载。异常中会给出确切的下载命令，请从仓库根目录执行：Docker 方案使用 Jupyter Lab 终端（**File → New → Terminal**，去掉 `uv run` 前缀），本地方案使用自己的 shell。免费数据集的批量下载命令见上方[数据要求](#data-requirements)。

<a id="missing-prerequisite-files"></a>

### 缺少前置文件

案例研究 notebook 会检查上游产物。如果缺少文件，notebook 会告诉你应先运行哪个 notebook。

<a id="slow-notebooks"></a>

### Notebook 很慢

某些模型训练 Notebook 需要几分钟。长时间运行的 Notebook 会在执行中打印进度。为了更快迭代，可以减少每个 Notebook 顶部参数单元中的数据范围。
