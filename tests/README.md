# Notebook 测试套件

本仓库的每个 notebook 都通过 [Papermill](https://papermill.readthedocs.io/) 参数注入测试。生产和测试始终运行同一条代码路径；区别只在数据规模。

---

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

## 工作原理

### Papermill 参数注入

每个 notebook 都有一个带 `# %% tags=["parameters"]` 的 cell，里面是 **生产默认值**，也就是读者在书中看到的值：

```python
# %% tags=["parameters"]
MAX_SYMBOLS = 0      # 0 表示使用全部标的（生产默认值）
N_EPOCHS = 500
START_DATE = "2006-01-01"
```

测试时，Papermill 会在 tagged cell 后创建一个 **injected cell**，覆盖选定参数：

```python
# 由 Papermill 注入
MAX_SYMBOLS = 15     # 缩小样本以加快执行
N_EPOCHS = 2
```

Notebook 代码只看到最终覆盖后的值。**没有 `if TEST:` 分支**；始终是同一代码路径，只是数据更少或迭代次数更少。

### 输出隔离

测试会把 `ML4T_OUTPUT_DIR` 设置为临时目录。所有 notebook 写入（`get_output_dir()`、`get_case_study_dir()`）都会重定向到那里，因此生产产物（训练模型、回测结果）不会被覆盖。

### 种子 Fixtures

下游 notebook（Ch11+）需要上游流水线输出（特征、标签、模型预测）。测试不在每次运行时执行完整流水线，而是由 `tests/fixtures/seed_results.py` 创建最小但 schema 正确的 fixtures：

- Registry databases（`run_log/registry.db`），包含真实感的 `training_runs`、`prediction_sets` 和 `backtest` 记录
- Feature parquets（350 行 × 15 symbols）
- Label parquets（每个案例研究 5 个 label variants）
- Prediction parquets（每个模型 200 行）

Fixtures 是确定性的，并且只在文件不存在时写入；真实上游结果优先。

---

## 测试数据

### 架构

测试需要两类数据：**原始市场数据**（loader 读取）和 **流水线中间产物**（下游 notebook 消费）。二者都位于 CI 自动拉取的私有仓库。

```
~/ml4t/test-data/                  # 本地 clone 的 ml4t/third-edition-test-data（约 2 GB 私有 GitHub 仓库）
├── data/                          # 预子采样原始数据（553 MB）
│   ├── etfs/                      # 15 只最流动 ETF（完整日期范围）
│   ├── crypto/                    # 5 个最大 perps
│   ├── futures/                   # 8 个 CME products
│   ├── fx/                        # 8 个主要货币对
│   ├── equities/                  # 50 只美国股票、3 个 NASDAQ-100（分钟 bars）
│   │   ├── microstructure/        # Ch03 synthetic ITCH/LOB/MBO
│   │   └── firm_characteristics/  # 每月 200 个最高观测股票
│   ├── factors/                   # Fama-French + AQR
│   └── manifest.json              # 每个数据集的 symbol counts
│
└── intermediates/                 # 预计算流水线输出（301 MB）
    ├── etfs/                      # registry.db、features、labels、predictions
    ├── crypto_perps_funding/
    ├── ...                        # 全部 9 个案例研究
    └── _metadata.json             # 生成时间戳和参数
```

**关键设计决策：**

- **同一 schema，更少 symbols**：loader 无需改代码即可工作。保留完整日期范围，因此 cross-validation folds 仍有效。
- **预计算中间产物**：从零运行 9 个案例研究流水线约需 25 分钟。预计算并提供结果，让 CI 聚焦测试单个 notebook。
- **Fixtures 作为兜底**：如果中间产物缺失，或新 notebook 需要未预计算的数据，`seed_results.py` 会在测试时生成最小占位产物。

### 本地运行测试

**有 test-data 仓库**（完整测试覆盖）：

```bash
# 首次 clone test data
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

# Fixtures 会为缺失中间产物自动生成
uv run pytest tests/test_chapter_notebooks.py -v -k "01_ols_inference"
```

### 重新生成测试数据

如果数据 schema 或流水线逻辑发生变化，重新生成测试数据：

```bash
# 1. 子采样原始数据
uv run python tests/create_test_data.py --output ~/ml4t/test-data

# 2. 生成流水线中间产物（运行全部 9 个案例研究，约 25 分钟）
ML4T_DATA_PATH=~/ml4t/test-data/data \
ML4T_OUTPUT_DIR=~/ml4t/test-data/intermediates \
  uv run python tests/_internal/generate_intermediates.py

# 3. 提交并推送到 test-data repo
cd ~/ml4t/test-data && git add -A && git commit -m "regenerate test data"
```

---

## 环境

每个 notebook 都通过 `overrides.yaml` 中的 `docker_env` 精确分配到一个 Docker 环境。

| 环境 | Docker 服务 | Notebook 数量 | 提供内容 |
|------|-------------|---------------|----------|
| `ml4t` | `ml4t` | ~410 | CPU、全部 Python 包 |
| `gpu` | `ml4t-gpu` | ~31 | NVIDIA GPU（PyTorch CUDA） |
| `py312` | `py312` | ~10 | gensim、signatory、esig、pfhedge、tfcausalimpact（Python 3.12） |
| `benchmark` | `benchmark` + 数据库服务 | 2 | TimescaleDB、ClickHouse、QuestDB、InfluxDB |
| `neo4j` | `ml4t` + Neo4j 服务 | 7 | Neo4j 图数据库 |

除非另有标签，notebook 默认使用 `ml4t`。多环境标签（例如 `docker_env: ml4t+neo4j+gpu`）要求所有列出的服务都可用。

测试运行器（`scripts/run_all_tests.sh`）会遍历环境，只运行标记到当前环境的 notebook。

---

## 覆盖参数格式

每个 notebook 的配置位于 `tests/overrides.yaml`：

```yaml
05_synthetic_data/01_timegan:
  docker_env: gpu          # 只在 GPU 环境运行
  timeout: 600             # 测试被杀掉前的最大秒数
  parameters:              # Papermill 参数覆盖
    TRAIN_STEPS: 100
    BATCH_SIZE: 32

case_studies/etfs/07_gbm:
  timeout: 300
  parameters:
    MAX_SYMBOLS: 15
    START_DATE: "2020-01-01"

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

---

## 文件

| 文件 | 用途 |
|------|------|
| `test_chapter_notebooks.py` | Ch01-Ch27 教学 notebook 的参数化测试 |
| `test_case_studies.py` | 全部 9 个案例研究流水线的参数化测试 |
| `test_backtest_schedule.py` | 回测专用集成测试 |
| `conftest.py` | 会话 fixture：数据目录、输出播种、配置修补 |
| `pm_helpers.py` | Papermill 执行、覆盖参数加载、Docker 环境检测 |
| `overrides.yaml` | 每个 notebook 的参数覆盖、超时、跳过/环境标签 |
| `fixtures/seed_results.py` | Registry 数据库与 Parquet fixture 生成 |
| `_internal/` | 生成测试数据和中间产物的脚本（测试时不运行） |

---

## CI 流水线

GitHub Actions 会在每次 push 和 PR 上运行测试：

1. **检出**代码与测试数据仓库（通过 deploy key）。
2. **写入**中间产物到 `ML4T_OUTPUT_DIR`。
3. **运行** Docker 容器内的 pytest（每个环境一个 job）。
4. **上传** JUnit XML 结果作为 artifacts。

完整配置见 `.github/workflows/test.yml`。

---

## 添加新 Notebook

1. 添加带生产默认值的 `# %% tags=["parameters"]` cell。
2. 在 `overrides.yaml` 中添加 timeout 和参数覆盖。
3. 如果需要 GPU，添加 `docker_env: gpu`。
4. 运行：`./scripts/run_all_tests.sh ml4t`（或相关环境）。
5. 如果 notebook 依赖上游流水线输出，确保 `seed_results.py` 生成必要 fixtures。
