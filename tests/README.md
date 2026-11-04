<a id="notebook-test-suite"></a>

# Notebook 测试套件

本仓库的每个 notebook 都通过 [Papermill](https://papermill.readthedocs.io/) 参数注入测试。生产和测试始终运行同一条代码路径；区别只在数据规模。

---

<a id="quick-start"></a>

## 快速开始

```bash
# 运行全部环境（ml4t、gpu、py312、benchmark、neo4j）
./scripts/run_all_tests.sh

# 运行单个环境
./scripts/run_all_tests.sh ml4t

# 重新运行全部（忽略已通过记录）
./scripts/run_all_tests.sh --force

# 通过 pytest 运行特定 notebook
docker compose run --rm ml4t pytest tests/test_chapter_notebooks.py -v -k "01_timegan"

# 本地运行（使用 uv）
uv run pytest tests/test_chapter_notebooks.py -v -k "11_ml_pipeline"
```

---

<a id="how-it-works"></a>

## 工作原理

<a id="papermill-parameter-injection"></a>

### Papermill 参数注入

每个 Notebook 都有一个带 `# %% tags=["parameters"]` 标记的单元，里面是**生产默认值**，也就是读者在书中看到的值：

```python
# %% tags=["parameters"]
MAX_SYMBOLS = 0      # 0 表示使用全部标的（生产默认值）
N_EPOCHS = 500
START_DATE = "2006-01-01"
```

测试时，Papermill 会在带标记的单元后创建一个**注入单元**，覆盖选定参数：

```python
# 由 Papermill 注入
MAX_SYMBOLS = 15     # 缩小样本以加快执行
N_EPOCHS = 2
```

Notebook 代码只看到最终覆盖后的值。**没有 `if TEST:` 分支**；始终是同一代码路径，只是数据更少或迭代次数更少。

<a id="output-isolation"></a>

### 输出隔离

测试会把 `ML4T_OUTPUT_DIR` 设置为临时目录。所有 notebook 写入（`get_output_dir()`、`get_case_study_dir()`）都会重定向到那里，因此生产产物（训练模型、回测结果）不会被覆盖。

<a id="seeded-fixtures"></a>

### 预置测试数据

下游 Notebook（第 11 章起）需要上游流程输出（特征、标签、模型预测）。测试不在每次运行时执行完整流程，而是由 `tests/fixtures/seed_results.py` 创建最小但数据结构正确的测试数据（fixtures）：

- 注册表数据库（`run_log/registry.db`），包含贴近实际的 `training_runs`、`prediction_sets` 和 `backtest` 记录
- 特征 parquet（350 行 × 15 个标的）
- 标签 parquet（每个案例研究 5 种标签变体）
- 预测 parquet（每个模型 200 行）

测试数据是确定性的，并且只在文件不存在时写入；真实上游结果优先。

---

<a id="test-data"></a>

## 测试数据

<a id="architecture"></a>

### 架构

测试需要两类数据：**原始市场数据**（加载函数读取）和**流程中间产物**（下游 Notebook 使用）。二者都位于 CI 自动拉取的私有仓库。

```
~/ml4t/test-data/                  # 本地克隆的 ml4t/third-edition-test-data（约 2 GB 私有 GitHub 仓库）
├── data/                          # 预先抽样的原始数据（553 MB）
│   ├── etfs/                      # 流动性最高的 15 只 ETF（完整日期范围）
│   ├── crypto/                    # 规模最大的 5 个永续合约
│   ├── futures/                   # 8 个 CME 品种
│   ├── fx/                        # 8 个主要货币对
│   ├── equities/                  # 50 只美国股票、3 只 NASDAQ-100 股票（分钟 K 线）
│   │   ├── microstructure/        # 第 3 章所用的合成 ITCH/LOB/MBO 数据
│   │   └── firm_characteristics/  # 每月观测最多的 200 个标的
│   ├── factors/                   # Fama-French + AQR
│   └── manifest.json              # 每个数据集的标的数量
│
└── intermediates/                 # 预计算流水线输出（301 MB）
    ├── etfs/                      # registry.db、features、labels、predictions
    ├── crypto_perps_funding/
    ├── ...                        # 全部 9 个案例研究
    └── _metadata.json             # 生成时间戳和参数
```

**关键设计决策：**

- **相同数据结构、更少标的**：加载函数无需改代码即可工作。保留完整日期范围，因此交叉验证各折仍有效。
- **预计算中间产物**：从零运行 9 个案例研究流水线约需 25 分钟。预计算并提供结果，让 CI 聚焦测试单个 notebook。
- **测试数据作为兜底**：如果中间产物缺失，或新 Notebook 需要未预计算的数据，`seed_results.py` 会在测试时生成最小占位产物。

<a id="running-tests-locally"></a>

### 本地运行测试

**有 test-data 仓库**（完整测试覆盖）：

```bash
# 首次克隆测试数据
git clone git@github.com:ml4t/third-edition-test-data.git ~/ml4t/test-data

# 指向测试数据
export ML4T_DATA_PATH=~/ml4t/test-data/data
export ML4T_OUTPUT_DIR=/tmp/ml4t-test-output

# 写入中间产物
mkdir -p $ML4T_OUTPUT_DIR
cp -r ~/ml4t/test-data/intermediates/* $ML4T_OUTPUT_DIR/

# 运行测试
uv run pytest tests/test_chapter_notebooks.py -v -k "11_ml_pipeline"
```

**没有 test-data 仓库**（有限覆盖）：

```bash
# 指向你的生产数据
export ML4T_DATA_PATH=/path/to/your/data
export ML4T_OUTPUT_DIR=/tmp/ml4t-test-output

# 自动生成测试数据，补充缺失的中间产物
uv run pytest tests/test_chapter_notebooks.py -v -k "01_ols_inference"
```

<a id="regenerating-test-data"></a>

### 重新生成测试数据

如果数据结构或流程逻辑发生变化，重新生成测试数据：

```bash
# 1. 子采样原始数据
uv run python tests/create_test_data.py --output ~/ml4t/test-data

# 2. 生成流水线中间产物（运行全部 9 个案例研究，约 25 分钟）
ML4T_DATA_PATH=~/ml4t/test-data/data \
ML4T_OUTPUT_DIR=~/ml4t/test-data/intermediates \
  uv run python tests/_internal/generate_intermediates.py

# 3. 提交并推送到 test-data 仓库
cd ~/ml4t/test-data && git add -A && git commit -m "regenerate test data"
```

---

<a id="environments"></a>

## 环境

每个 notebook 都通过 `overrides.yaml` 中的 `docker_env` 精确分配到一个 Docker 环境。

| 环境 | Docker 服务 | Notebook 数量 | 提供的能力 |
|-------------|---------------|-----------|-----------------|
| `ml4t` | `ml4t` | 约 410 | CPU、全部 Python 包 |
| `gpu` | `ml4t-gpu` | 约 31 | NVIDIA GPU（PyTorch CUDA） |
| `py312` | `py312` | ~10 | gensim, signatory, esig, tfcausalimpact (Python 3.12) |
| `benchmark` | `benchmark` 与数据库服务 | 2 | TimescaleDB、ClickHouse、QuestDB、InfluxDB |
| `neo4j` | `ml4t` 与 Neo4j 服务 | 7 | Neo4j 图数据库 |

除非另有标签，notebook 默认使用 `ml4t`。多环境标签（例如 `docker_env: ml4t+neo4j+gpu`）要求所有列出的服务都可用。

测试运行器（`scripts/run_all_tests.sh`）会遍历环境，只运行标记到当前环境的 notebook。

---

<a id="override-format"></a>

## 覆盖参数格式

每个 notebook 的配置位于 `tests/overrides.yaml`：

```yaml
11_ml_pipeline/01_ols_inference:
  timeout: 300             # 终止测试前允许的最长秒数
  parameters:              # Papermill 参数覆盖
    MAX_SYMBOLS: 10
    MAX_TRAIN_ROWS: 5000

case_studies/etfs/07_gbm:
  timeout: 180
  parameters:
    MAX_FOLDS: 2
    MAX_SYMBOLS: 5

26_mlops_governance/05b_feast_live:
  skip: true               # 永不运行
  skip_reason: "Requires Feast feature server"
```

**覆盖参数字段：**

| 字段 | 默认值 | 用途 |
|------|--------|------|
| `timeout` | 300 | 单个 notebook 最大秒数 |
| `docker_env` | `ml4t` | 使用哪个 Docker 环境 |
| `skip` | false | 完全跳过该 notebook |
| `skip_reason` | - | 测试输出中的原因 |
| `parameters` | {} | Papermill 参数覆盖 |

<a id="a-parameter-has-to-be-one-the-notebook-can-actually-receive"></a>

### 参数必须能被 Notebook 实际接收

Papermill 将 `parameters` 区块作为一个单元，插入 Notebook 自身的
`# %% tags=["parameters"]` 单元之后；如果没有带标记的单元，则插在导入语句之前。
Notebook 在该位置之前的赋值都会被覆盖，因此不影响参数注入。但之后的两种情况会造成影响：

- **没有代码读取这个名称**，注入值落在了 Notebook 不会使用的变量中；
- **在读取之前，其他代码重新赋值**，Notebook 因而继续使用自身设置的数值。

Papermill 不会报告这两种情况：本文件虽记录了缩减参数，Notebook 却仍按生产默认值运行。
先读取值、再给同名变量重新赋值并没有问题，`case_studies/*/1*_causal_dml` 就是这样应用
`CV_FOLDS` 的，`if MAX_SYMBOLS == 0: MAX_SYMBOLS = len(universe)` 也是如此。
只有在 Notebook 中没有函数读取该名称，而且每条执行路径都会进行重新赋值时，才判定为覆盖。
检查无法确定的情况会保留，因为漏掉一行过时配置的代价小于拒绝一次实际有效的规模缩减。

`test_pm_helpers.py` 会使以下情况的构建失败：参数名称无法传达给对应 Notebook、
配置键指向不存在的 Notebook，或出现 YAML 锚点（共享区块会让针对一个 Notebook 的修复同时影响另外六个）。
这些扫描检查没有例外清单。如果某条配置被拒绝，应让 Notebook 读取该参数，或删除该配置，不要添加例外。

---

<a id="files"></a>

## 文件

| 文件 | 用途 |
|------|------|
| `test_chapter_notebooks.py` | Ch01-Ch27 教学 notebook 的参数化测试 |
| `test_case_studies.py` | 全部 9 个案例研究流水线的参数化测试 |
| `test_backtest_schedule.py` | 回测专用集成测试 |
| `conftest.py` | 会话 fixture：数据目录、输出预置、配置修补 |
| `pm_helpers.py` | Papermill 执行、覆盖参数加载、Docker 环境检测 |
| `overrides.yaml` | 每个 notebook 的参数覆盖、超时、跳过/环境标签 |
| `fixtures/seed_results.py` | 注册表数据库与 Parquet 测试数据生成 |
| `_internal/` | 生成测试数据和中间产物的脚本（测试时不运行） |

---

<a id="ci-pipeline"></a>

## CI 流水线

GitHub Actions 会在每次推送和拉取请求时运行测试：

1. **检出**代码与测试数据仓库（通过部署密钥）。
2. **写入**中间产物到 `ML4T_OUTPUT_DIR`。
3. **运行** Docker 容器内的 pytest（每个环境一个任务）。
4. **上传** JUnit XML 结果作为构建产物。

完整配置见 `.github/workflows/test.yml`。

---

<a id="adding-a-new-notebook"></a>

## 添加新 Notebook

1. 添加带生产默认值的 `# %% tags=["parameters"]` 单元。
2. 在 `overrides.yaml` 中添加超时与参数覆盖配置。
3. 如果需要 GPU，添加 `docker_env: gpu`。
4. 运行：`./scripts/run_all_tests.sh ml4t`（或相关环境）。
5. 如果 Notebook 依赖上游流程输出，确保 `seed_results.py` 生成必要的测试数据。
