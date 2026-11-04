<a id="docker-environments"></a>

# Docker 环境

预构建镜像发布在 Docker Hub（`docker.io/ml4t/`）。多数读者只需要主 `ml4t` 镜像。

<a id="images"></a>

## 镜像

| 镜像 | Docker Hub | Python | 平台 | 大小 |
|------|-----------|--------|------|------|
| **ml4t** | `ml4t/ml4t:latest` | 3.14 | amd64 + arm64 | ~12 GB / ~3 GB |
| **py312** | `ml4t/ml4t-py312:latest` | 3.12 | 仅 amd64 | ~9.6 GB |
| **benchmark** | `ml4t/ml4t-benchmark:latest` | 3.14 | amd64 + arm64 | ~1.7 GB |
| **rapids** | 本地构建 | 3.12 | amd64 + NVIDIA GPU | ~15 GB |

<a id="ml4t-main"></a>

### ml4t（主镜像）

覆盖全部 27 章和 9 个案例研究。包含支持 CUDA 12.8 的 PyTorch、LightGBM、scikit-learn、Polars、Plotly，以及全部 ML4T 库。

```bash
docker compose pull ml4t
docker compose up ml4t                    # 在 http://localhost:8888 访问 Jupyter Lab
docker compose run --rm ml4t python 11_ml_pipeline/01_ols_inference.py   # 运行单个 Notebook，无需 Jupyter
```

GPU 直通（同一镜像，需要 NVIDIA 运行时）：

```bash
docker compose --profile gpu run --rm ml4t-gpu python 13_dl_time_series/01_core_architectures.py
```

<a id="py312-python-312-dependencies"></a>

### py312（Python 3.12 依赖）

用于依赖库尚无 Python 3.14 wheel 安装包的 Notebook：

| Notebook | 依赖库 |
|----------|---------|
| 第 5 章 `03_sigcwgan_signatures` | signatory |
| 第 9 章 `06_path_signatures` | signatory, esig |
| 第 10 章 `01_word2vec`、`02_asset_embeddings`、`03_sentiment_evolution` | gensim |
| 第 15 章 `06_fed_announcement_bsts` | tfcausalimpact (TFP BSTS) |

```bash
docker compose --profile py312 pull py312
docker compose --profile py312 run --rm py312 python 05_synthetic_data/03_sigcwgan_signatures.py
docker compose --profile py312 run --rm py312 \
  /opt/bsts/bin/python 15_causal_estimation/06_fed_announcement_bsts.py
```

第 15 章的命令使用隔离的 `/opt/bsts` 解释器。其他 py312 Notebook 仍使用默认的
`/opt/ml4t` 解释器，其 NumPy 2 路径签名、gensim 和 pfhedge 依赖保持不变。

没有原生 arm64 镜像。在 Apple Silicon 上，可阅读仓库中已提交的 `.ipynb` 输出，
或设置 `DOCKER_DEFAULT_PLATFORM=linux/amd64`，通过 Rosetta 运行 amd64 镜像。

<a id="benchmark-storage-benchmarks"></a>

### benchmark（存储基准）

用于第 2 章文件格式与数据库存储基准（TimescaleDB、ClickHouse、QuestDB、InfluxDB）。

```bash
docker compose pull benchmark

# 启动数据库服务
docker compose --profile benchmark up -d timescaledb clickhouse questdb influxdb

# 运行基准测试
docker compose --profile benchmark run --rm benchmark \
  python 02_financial_data_universe/21_storage_benchmark_database.py

# 停止数据库
docker compose --profile benchmark down
```

<a id="rapids-gpu-benchmarks"></a>

### rapids（GPU 基准）

用于第 12 章 RAPIDS cuML 和 LightGBM CUDA 的 GBM GPU 基准测试。需要 NVIDIA GPU，且必须本地构建：

```bash
docker compose --profile rapids build rapids
docker compose --profile rapids run --rm rapids python 12_gradient_boosting/02_gbm_comparison.py
```

<a id="directory-structure"></a>

## 目录结构

```
envs/
├── README.md                  # 本文件
├── ml4t/Dockerfile            # 主镜像（Python 3.14）
├── py312/
│   ├── Dockerfile             # Python 3.12，用于 signatory/esig/gensim/pfhedge/tfcausalimpact
│   └── pyproject.toml         # py312 专用依赖
├── benchmark/
│   ├── Dockerfile             # 带数据库客户端的 benchmark 镜像
│   └── pyproject.toml         # benchmark 专用依赖
├── rapids/
│   └── Dockerfile             # RAPIDS cuML + LightGBM CUDA
└── test_all_imports.py        # 导入验证脚本（63 个包）
```

<a id="import-verification"></a>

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

| 镜像 | 软件包 | ML4T 库 | 工具模块 | 章节 |
|-------|----------|-----------|---------------|----------|
| **ml4t** | 50 个第三方包 | 6（data、engineer、models、diagnostic、backtest、live） | 22（4 个仓库工具模块、18 个案例研究工具模块） | 第 1-26 章 |
| **py312** | 4（signatory、esig、gensim、tfcausalimpact） | 1（diagnostic） | — | 第 5、9、10、12、14、15 章 |
| **benchmark** | 5（duckdb、tables、数据库客户端） | 0 | — | 第 2 章 |

测试按章节分组包，因此失败会直接映射到受影响的 notebook。退出码为 0 表示全部通过，1 表示存在失败。运行 ml4t 测试时，py312 专用包会以信息形式列出。

<a id="building-locally"></a>

## 本地构建

如果你更愿意从源码构建，而不是从 Docker Hub 拉取：

```bash
docker compose build ml4t                       # x86 约 45 分钟，ARM64 约 15 分钟
docker compose --profile py312 build py312      # 约 30 分钟
docker compose --profile benchmark build benchmark  # 约 10 分钟
```
