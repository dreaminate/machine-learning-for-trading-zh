# 运行 Notebook

本指南说明如何执行 notebook、使用案例研究，并实验你自己的策略。

---

## 两种运行方式

### 方案 A：Docker（推荐）

Docker 通过 Docker Hub 上的预构建镜像，为所有平台提供一致环境。完成[安装](installation.md)后：

```bash
# 拉取镜像（一次性；x86 约 12 GB，ARM64 约 3 GB）
docker compose pull ml4t

# 启动 Jupyter Lab
docker compose up ml4t
# 打开 http://localhost:8888

# 直接运行 notebook
docker compose run --rm ml4t python 11_ml_pipeline/01_ols_inference.py

# 使用 GPU 运行（深度学习章节）
docker compose --profile gpu run --rm ml4t-gpu python 13_dl_time_series/01_core_architectures.py
```

Docker 覆盖全部 27 章和 9 个案例研究中的 **所有** notebook，但少数需要非默认 profile，例如 `py312`、`benchmark` 或 `rapids`。

### 方案 B：本地 uv（进阶）

[uv](https://docs.astral.sh/uv/) 是一个快速 Python 包管理器，会自动处理虚拟环境。本地安装可覆盖约 90% 的 notebook；少数仍需要 Docker：

| 仅支持 Docker 的 Notebook | 原因 | 镜像 |
|---------------------------|------|------|
| Ch05 `03_sigcwgan_signatures` | signatory（无 Python 3.14 wheel） | py312 |
| Ch09 `06_path_signatures`, `12_wasserstein_regimes` | signatory, esig（无 Python 3.14 wheel） | py312 |
| Ch10 `01_word2vec`, `02_asset_embeddings`, `03_sentiment_evolution` | gensim（无 Python 3.14 wheel） | py312 |
| Ch12 `10_shap_nlp_sentiment` | Python 3.14 + shap 上的 torch CUDA bug | py312 |
| Ch14 `06_conditional_autoencoder` | Python 3.14 + shap 上的 torch CUDA bug | py312 |
| Ch15 `06_fed_announcement_bsts` | tfcausalimpact（TFP BSTS, py<3.13） | py312 |
| Ch21 `05_deep_hedging_pfhedge` | pfhedge（未维护，numpy<2） | py312 |
| Ch02 `21_storage_benchmark_database` | 需要 benchmark 镜像和数据库服务 | benchmark |
| Ch12 `02_gbm_comparison`（GPU 部分） | RAPIDS cuML、LightGBM CUDA | rapids |

```bash
# 安装 uv（如果尚未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 克隆仓库
git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
cd machine-learning-for-trading

# 设置环境
cp .env.example .env
# 编辑 .env，加入 API keys（见 data/README.md）

# 安装全部依赖
uv sync

# 运行 notebook
uv run python 11_ml_pipeline/01_ols_inference.py
```

**本地安装平台说明：**

- 需要 **Python 3.14+**
- **TA-Lib** 必须单独安装（[instructions](https://ta-lib.github.io/ta-lib-python/install.html)）
- **GPU**：如果已安装 NVIDIA drivers，PyTorch 会自动检测 CUDA
- **Apple Silicon**：多数包都有原生 ARM64 wheels；上表中的 py312 notebook 无法在 ARM64 上运行，请查看已预执行的 `.ipynb` 文件

---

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

**重要**：始终从仓库根目录运行。从子目录运行会因 `ImportError: No module named 'utils'` 失败。

---

## 章节 Notebook

每个章节目录包含演示书中概念的教学 notebook：

```
07_defining_the_learning_task/
  01_data_preprocessing.py       # Notebook（Jupytext source）
  01_data_preprocessing.ipynb    # Notebook（Jupyter，含输出）
  02_label_methods.py
  ...
  README.md                      # 章节总览和 notebook 指南
```

这些 notebook 是自包含的。你可以在同一章内按顺序运行，也可以跳到任何感兴趣的 notebook；多数章节 notebook 只依赖已下载数据，不依赖其他 notebook。

---

## 案例研究 Notebook

每个案例研究都把 **同一套端到端研究工作流** 应用于不同市场：ETF、加密永续合约、日内股票、期权、外汇、期货和股票因子面板。每个案例都是一条 **pipeline**：每个阶段写出产物（labels、features、predictions、backtests），后续阶段读取这些产物。阶段已经写好且可扩展，但阅读方式像一条研究过程：可以从头跑到底，也可以打开任意阶段、修改后从那里重新运行。

### 工作流

每个案例研究都遵循相同阶段顺序，并且 **每个阶段映射到一个图书章节**。不同案例研究的 stage *编号* 可能不同，因为不同市场会有不同模型家族阶段（深度学习架构多或少、是否适用潜在因子模型等），但阶段顺序在所有案例中一致：

| 阶段 | 章节 | 功能 |
|-------|---------|------|
| 可行性 | Ch6 | 标的池宽度、PIT 可用性、期限-成本可行性、walk-forward 设置 |
| 标签 | Ch7 | 前瞻收益与分类标签，配合 walk-forward 切分 |
| 财务特征 | Ch8 | 动量、波动率、carry 和横截面排序特征 |
| 基于模型的特征 | Ch9 | 来自 walk-forward 拟合的 ARIMA、GARCH、HMM 和频谱特征 |
| 评估 | Ch7-Ch9 | 全部工程特征的特征-标签 IC 诊断 |
| 线性模型 | Ch11 | 每个后续模型都必须超越的 Ridge / LASSO / ElasticNet 基线 |
| 梯度提升 | Ch12 | 使用 Optuna 调参的 LightGBM |
| 表格深度学习 | Ch12 | TabM / TabPFN 表格深度学习 |
| 序列深度学习 | Ch13 | LSTM、TCN、TSMixer、PatchTST（架构随市场而变） |
| 潜在因子 | Ch14 | PCA、IPCA、autoencoder、SDF（适用时） |
| 因果 DML | Ch15 | Double ML：信号是否导致收益，还是反映 confounder |
| 模型分析 | Ch11-Ch15 | 跨模型家族 IC 比较、fold stability、checkpoint sensitivity |
| 回测 | Ch16 | 策略仿真，并用 equal-weight benchmark 证伪 |
| 组合构建 | Ch17 | Score-weighted、risk-parity、inverse-vol、MVO、HRP、conformal allocation |
| 成本 | Ch18 | 交易成本对 edge 的影响 |
| 风险管理 | Ch19 | Position-level stop、trailing stop、time exit |
| 策略分析 | Ch20 | 端到端评估：IC、Sharpe、cost survival、holdout |

每个案例研究自己的 `README.md` 会列出其精确 stage 文件和映射。要查看某个案例研究的 stages：

```bash
ls case_studies/etfs/        # 01_feasibility_analysis.py … 18_strategy_analysis.py
```

### 端到端运行案例研究

从仓库根目录按顺序运行 stages。以 ETF 案例研究（`01`-`18`）为例：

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

# 构建策略：backtest、portfolio、costs、risk、synthesis（Ch16-Ch20）
uv run python case_studies/etfs/14_backtest.py
uv run python case_studies/etfs/15_portfolio_management.py
uv run python case_studies/etfs/16_costs.py
uv run python case_studies/etfs/17_risk_management.py
uv run python case_studies/etfs/18_strategy_analysis.py
```

每个阶段都会检查自己需要的产物；如果缺失，会告诉你应先运行哪个早期阶段，因此可以从中途继续。

### 运行日志

每次模型训练、prediction set、causal-effect estimate 和 backtest 都记录在对应案例研究的 **运行日志**（`run_log/`）中。SQLite catalog `run_log/registry.db` 是书中各项指标的统一记录来源，包括 IC、Sharpe ratio 和 drawdown 等。

Schema 和查询 API 见 [`case_studies/RUN_LOG.md`](../case_studies/RUN_LOG.md)。

### 预计算结果（下载产物）

端到端运行全部九个案例研究流水线（训练约 50 个模型配置、每个案例运行约 1,000 次回测）需要数天计算。为了让你能立即探索结果，本仓库通过 **GitHub release** 提供精选产物子集：

```bash
# 下载全部案例研究产物（总计约 1.6 GB）
uv run python scripts/download_artifacts.py

# 下载单个案例研究
uv run python scripts/download_artifacts.py --cs etfs

# 查看已安装内容
uv run python scripts/download_artifacts.py --list
```

这会填充 `case_studies/{cs}/run_log/`，内容包括：

- **`registry.db`**：完整指标数据库（全部训练运行、预测、回测）
- **每个模型家族的最佳预测**：用于跨模型比较的验证集预测（Ch11-15 insight notebooks）
- **按 IC 排名前 10 的预测**：用于 backtest analysis（Ch16）
- **按阶段筛选的顶级回测**：signal、allocation、cost sensitivity（Ch17-19 strategy notebooks）
- **Holdout predictions**：用于 out-of-sample synthesis（Ch20）

有了这些产物，你可以：

1. **立即浏览结果**：model-analysis 和 strategy-analysis stages 会从 registry 加载预测和指标。
2. **选择性复现**：运行任意模型 notebook 来验证或扩展结果。
3. **实验**：新 runs 会自动注册，并与随书基线共存。
4. **比较**：分析 notebook 会查询 registry 中已有的所有内容，因此你的实验会与书中结果并列出现。

**不包含什么**：每个案例研究约 1,000 个回测变体的完整集合（合计约 97 GB）。下载内容提供书中讨论的约 20 个最佳配置。你可以自行运行 backtest stages 生成其余部分。

---

## 实验

案例研究 pipeline 是为实验设计的。常见工作流如下：

### 尝试不同模型超参数

打开一个模型 notebook（例如 `07_gbm.py`），修改配置并运行。新 run 会用唯一 hash 注册，你的结果会与原始结果共存。

```python
# 在 07_gbm.py 中修改参数网格：
PARAM_GRID = {
    "num_leaves": [31, 63, 127],      # 尝试更复杂的树
    "learning_rate": [0.01, 0.05],     # 比较不同学习率
    "min_child_samples": [20, 50],
}
```

### 尝试不同回测配置

修改 signal-to-position mapping、成本假设或头寸规模：

```python
# 在 14_backtest.py 中修改策略：
TOP_N = 10              # 持有前 10 名，而不是前 20 名
COST_BPS = 15           # 提高交易成本假设
REBALANCE_FREQ = "W"    # 周度再平衡，而不是月度
```

### 比较你的实验

打开分析 notebook，它会自动读取所有 registry entries：

```bash
uv run python case_studies/etfs/18_strategy_analysis.py
# 将新增运行与书中基线并列展示
```

---

## 数据要求

Notebook 需要已下载的数据集。完整数据指南见 [`data/README.md`](../data/README.md)。

**免费数据快速开始：**

```bash
# 下载 ETF 数据（Yahoo Finance，无需 API key）
uv run python data/etfs/market/download.py

# 下载全部免费数据集
uv run python data/download_all.py --free-only
```

部分数据集需要 API keys（在 `.env` 中设置）：

- **OANDA**（FX pairs）：从 [oanda.com](https://www.oanda.com/) 获取免费 API key
- **NASDAQ Data Link**（US equities）：从 [data.nasdaq.com](https://data.nasdaq.com/) 获取免费 API key
- **Databento**（CME futures）：从 [databento.com](https://databento.com/) 注册获得 $125 免费额度
- **AlgoSeek**（microstructure、options）：需要商业许可

---

## 使用 Papermill 加速执行

每个 notebook 都有一个 **parameters cell**（`# %% tags=["parameters"]`），其中是生产默认值，也就是书中使用的值。[Papermill](https://papermill.readthedocs.io/) 可以注入覆盖值，减少数据范围、训练 epoch 或 universe 大小，使 notebook 在几分钟内完成，而不是几个小时。

### 工作方式

1. parameters cell 定义生产值：

   ```python
   # %% tags=["parameters"]
   MAX_SYMBOLS = 0      # 0 表示使用全部标的（生产默认值）
   N_EPOCHS = 500
   START_DATE = "2006-01-01"
   ```

2. Papermill 在 tagged cell 后创建一个 *injected* cell，覆盖选定值：

   ```python
   # 由 Papermill 注入
   MAX_SYMBOLS = 15     # 缩小样本以加快执行
   N_EPOCHS = 2
   ```

3. Notebook 代码只看到最终覆盖后的值。**始终运行同一代码路径**，没有 `if TEST:` 分支。

### 使用覆盖值运行单个 Notebook

```bash
# 使用缩减参数运行（输出到 /dev/null）
uv run papermill notebook.ipynb /dev/null \
    --cwd . -k python3 \
    -p MAX_SYMBOLS 15 \
    -p N_EPOCHS 2

# 或保存执行后的 notebook
uv run papermill notebook.ipynb output.ipynb \
    --cwd . -k python3 \
    -p MAX_SYMBOLS 15
```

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

### 覆盖配置

测试参数覆盖定义在 `tests/overrides.yaml` 中，以 notebook 路径作为 key：

```yaml
# 示例条目
11_ml_pipeline/01_ols_inference:
  timeout: 180
  parameters:
    MAX_SYMBOLS: 15

case_studies/etfs/07_gbm:
  timeout: 300
  parameters:
    MAX_SYMBOLS: 15
    START_DATE: "2020-01-01"
```

**按你的机器定制**：复制 `tests/overrides.yaml` 到 `tests/overrides.local.yaml`（gitignored），调整 timeout 或参数值。测试 runner 会优先检查本地文件。

### 输出隔离

设置环境变量 `ML4T_OUTPUT_DIR` 后（`pytest` 会自动设置），所有 notebook 输出都会重定向到临时目录。这样测试运行不会覆盖训练模型或回测结果等生产产物。

```bash
# 手动输出隔离
ML4T_OUTPUT_DIR=/tmp/ml4t-test uv run python case_studies/etfs/07_gbm.py
```

---

## 无界面执行

在没有显示器的环境中运行 notebook（例如服务器或 CI）：

```bash
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python notebook.py
```

---

## 故障排除

### "No module named 'utils'"

你正在从子目录运行。始终从仓库根目录运行：

```bash
# 错误
cd 11_ml_pipeline && python 01_ols_inference.py

# 正确
uv run python 11_ml_pipeline/01_ols_inference.py
```

### 缺少前置文件

案例研究 notebook 会检查上游产物。如果缺少文件，notebook 会告诉你应先运行哪个 notebook。

### Notebook 很慢

某些模型训练 notebook 需要几分钟。长时间运行的 notebook 会在执行中打印进度。为了更快迭代，可以减少每个 notebook 顶部 parameters cell 中的数据范围。
