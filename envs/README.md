# Docker 环境

预构建镜像发布在 Docker Hub（`docker.io/ml4t/`）。多数读者只需要主 `ml4t` 镜像。

## 镜像

| 镜像 | Docker Hub | Python | 平台 | 大小 |
|------|-----------|--------|------|------|
| **ml4t** | `ml4t/ml4t:latest` | 3.14 | amd64 + arm64 | ~12 GB / ~3 GB |
| **py312** | `ml4t/ml4t-py312:latest` | 3.12 | 仅 amd64 | ~9.6 GB |
| **benchmark** | `ml4t/ml4t-benchmark:latest` | 3.14 | amd64 + arm64 | ~1.7 GB |
| **rapids** | 本地构建 | 3.12 | amd64 + NVIDIA GPU | ~15 GB |

### ml4t（主镜像）

覆盖全部 27 章和 9 个案例研究。包含支持 CUDA 12.8 的 PyTorch、LightGBM、scikit-learn、Polars、Plotly，以及全部 ML4T libraries。

```bash
docker compose pull ml4t
docker compose up ml4t                    # Jupyter Lab 地址：http://localhost:8888
docker compose run --rm ml4t python nb.py # 直接运行 notebook
```

GPU 直通（同一镜像，需要 NVIDIA runtime）：

```bash
docker compose --profile gpu run --rm ml4t-gpu python notebook.py
```

### py312（Python 3.12 依赖）

用于需要无 Python 3.14 wheel 库的 notebook：

| Notebook | 依赖库 |
|----------|---------|
| Ch05 `03_sigcwgan_signatures` | signatory |
| Ch09 `06_path_signatures`, `12_wasserstein_regimes` | signatory, esig |
| Ch10 `01_word2vec`, `02_asset_embeddings`, `03_sentiment_evolution` | gensim |
| Ch15 `06_fed_announcement_bsts` | tfcausalimpact（TFP BSTS） |
| Ch21 `05_deep_hedging_pfhedge` | pfhedge |

```bash
docker compose --profile py312 pull py312
docker compose --profile py312 run --rm py312 python 05_synthetic_data/03_sigcwgan_signatures.py
```

Apple Silicon 不支持该镜像；请查看已预执行的 `.ipynb` 文件。

### benchmark（存储基准）

用于第 2 章文件格式与数据库存储基准（TimescaleDB、ClickHouse、QuestDB、InfluxDB）。

```bash
docker compose pull benchmark

# 启动数据库服务
docker compose --profile benchmark up -d timescaledb clickhouse questdb influxdb

# 运行 benchmark
docker compose --profile benchmark run --rm benchmark \
  python 02_financial_data_universe/21_storage_benchmark_database.py

# 停止数据库
docker compose --profile benchmark down
```

### rapids（GPU 基准）

用于第 12 章 RAPIDS cuML 和 LightGBM CUDA 的 GBM GPU benchmark。需要 NVIDIA GPU，且必须本地构建：

```bash
docker compose --profile rapids build rapids
docker compose --profile rapids run --rm rapids python 12_gradient_boosting/02_gbm_comparison.py
```

## 目录结构

```
envs/
├── README.md                  # 本文件
├── ml4t/Dockerfile            # 主镜像（Python 3.14）
├── py312/
│   ├── Dockerfile             # Python 3.12，用于 signatory/esig/gensim/pfhedge/tfcausalimpact
│   └── pyproject.toml         # py312 专用依赖
├── benchmark/
│   ├── Dockerfile             # 带 DB clients 的 benchmark 镜像
│   └── pyproject.toml         # benchmark 专用依赖
├── rapids/
│   └── Dockerfile             # RAPIDS cuML + LightGBM CUDA
└── test_all_imports.py        # 导入验证脚本（63 个包）
```

## 导入验证

每个 Docker 镜像都有自测，用来验证 notebook 需要的包是否都能导入。拉取或构建镜像后运行它，确认环境健康：

```bash
# ml4t 镜像（内置命令）
docker compose run --rm ml4t ml4t-test-imports

# 或显式运行
docker compose run --rm ml4t python envs/test_all_imports.py

# py312 镜像
docker compose --profile py312 run --rm py312 python envs/test_all_imports.py --image py312

# Benchmark 镜像
docker compose --profile benchmark run --rm benchmark python envs/test_all_imports.py --image benchmark

# 测试特定章节
docker compose run --rm ml4t python envs/test_all_imports.py --chapter 15 --verbose
```

**每个镜像测试什么：**

| 镜像 | 第三方包 | ML4T 库 | 工具模块 | 章节 |
|------|----------|-----------|---------------|------|
| **ml4t** | 50 个第三方包 | 6（data、engineer、models、diagnostic、backtest、live） | 22（4 个仓库模块 + 18 个案例模块） | Ch01-Ch26 |
| **py312** | 5（signatory、esig、gensim、pfhedge、tfcausalimpact） | 1（diagnostic） | - | Ch05、Ch09、Ch10、Ch12、Ch14、Ch15、Ch21 |
| **benchmark** | 5（duckdb、tables、数据库客户端） | 0 | - | Ch02 |

测试按章节分组包，因此失败会直接映射到受影响的 notebook。退出码为 0 表示全部通过，1 表示存在失败。运行 ml4t 测试时，py312 专用包会以信息形式列出。

## 本地构建

如果你更愿意从源码构建，而不是从 Docker Hub 拉取：

```bash
docker compose build ml4t                       # x86 约 45 分钟，ARM64 约 15 分钟
docker compose --profile py312 build py312      # 约 30 分钟
docker compose --profile benchmark build benchmark  # 约 10 分钟
```
