# 安装指南

本指南带你配置 Docker，以运行 ML4T notebook。Docker Hub 上已有预构建镜像，因此几分钟内即可开始运行 notebook。

---

## 开始之前

本指南中的每条命令都应输入到你自己电脑上的 **终端**，不是 GitHub 网站。GitHub 负责保存代码；终端是你让本机获取并运行代码的地方。

| 平台 | 如何打开终端 |
|------|--------------|
| **Windows** | 开始菜单 -> 输入 `PowerShell` -> 打开 *Windows PowerShell*。下面部分步骤需要“以管理员身份运行”（*Run as administrator*）。 |
| **macOS** | 应用程序（Applications）-> 实用工具（Utilities）-> 终端（Terminal） |
| **Linux** | `Ctrl+Alt+T`，或搜索“终端”（*Terminal*） |

代码块中的命令应在终端提示符后逐行输入，然后按 Enter：

```bash
git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
```

命令参数要完全按原样输入。`--install` 是两个短横线紧跟单词，中间没有空格。`wsl -- install` 是另一条命令，不会得到你想要的结果。

如果提示 command not found，说明对应工具尚未安装。`git` 随 [Git for Windows](https://git-scm.com/download/win) 提供；macOS 可通过 Xcode command-line tools 安装（`xcode-select --install`）。

---

## 平台支持

| 平台 | ml4t | py312 | Benchmark | GPU |
|------|:----:|:-----:|:---------:|:---:|
| **Linux x86_64** | ✅ | ✅ | ✅ | ✅* |
| **Windows 11 (WSL2)** | ✅ | ✅ | ✅ | ✅* |
| **macOS Intel** | ✅ | ✅ | ✅ | - |
| **macOS Apple Silicon** | ✅ | - | ✅ | - |

\* 需要 NVIDIA GPU + nvidia-container-toolkit

### 我需要哪个镜像？

| 镜像 | 覆盖内容 | 平台 |
|------|----------|------|
| **ml4t** | 全部章节（Ch01-Ch27）+ 全部 9 个案例研究 | amd64 + arm64 |
| **ml4t-py312** | Ch05 NB01/03/07, Ch09 NB06/12, Ch10 NB01-03, Ch12 NB10, Ch14 NB06, Ch15 NB06, Ch21 deep_hedging（signatory、esig、gensim、pfhedge、tfcausalimpact） | 仅 amd64 |
| **benchmark** | Ch02 存储基准测试（DuckDB、HDF5、数据库客户端） | amd64 + arm64 |
| **rapids** | Ch12 GBM GPU 基准测试（RAPIDS cuML、LightGBM CUDA） | amd64 + NVIDIA GPU |

**多数读者只需要 `ml4t`。** 其他镜像用于特定 notebook。

**Apple Silicon 用户**：需要 `ml4t-py312` 的 notebook 无法在 ARM64 上运行，因为底层库（signatory、esig）没有 ARM64 builds。请在 GitHub 或 Jupyter 中查看已预执行的 `.ipynb` 文件。

---

## 快速开始（所有平台）

```bash
# 1. Clone 仓库
git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
cd machine-learning-for-trading

# 2. 复制环境模板
cp .env.example .env

# 3. 从 Docker Hub 拉取预构建镜像
docker compose pull ml4t

# 4. 启动 Jupyter Lab
docker compose up ml4t
# 打开 http://localhost:8888

# 5. 或直接运行一个 notebook
docker compose run --rm ml4t python 01_process_is_edge/factor_regimes.py
```

**就这些。** 不需要 build 步骤；Docker 会拉取预构建镜像（x86 约 12 GB，ARM64 约 3 GB）。

如果你更偏好本地构建，或需要修改环境：

```bash
docker compose build ml4t    # x86 约 45 分钟，ARM64 约 15 分钟
```

---

## 平台特定安装

### Ubuntu / Linux

```bash
# 安装 Docker
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
# 注销并重新登录，使 group membership 生效

# 验证
docker run --rm hello-world
docker compose version
```

如果缺少 Docker Compose：`sudo apt install docker-compose-plugin`

### Windows 11 (WSL2)

Windows 上的 Docker Desktop 会把 engine 运行在 WSL2 内。WSL2 必须先正常工作，Docker Desktop 才能启动。因此请按顺序完成步骤 1-3，不要跳过重启。

0. **检查硬件虚拟化是否开启。** WSL2 不能在未启用虚拟化时运行，而某些机器默认关闭。按 `Ctrl+Shift+Esc` -> *Performance* tab -> *CPU*，查看 **Virtualization**。

   - **Enabled**：继续步骤 1。
   - **Disabled**：在 BIOS/UEFI 设置中开启。该选项通常叫 *Intel VT-x*、*AMD-V* 或 *Virtualization Technology*。进入设置的按键因厂商而异，常见为启动时按 `F2`、`F10` 或 `Del`。在这里显示 Enabled 之前，下面步骤都不会成功。

1. **安装 WSL2 和 Linux 发行版。** 以 **Administrator** 身份打开 PowerShell：

   ```powershell
   wsl --install -d Ubuntu
   ```

   两个短横线，中间没有空格：`--install`，不是 `-- install`。`-d Ubuntu` 是必需的。没有它，某些 Windows 版本只安装 WSL runtime，而不安装 Linux distribution，后续步骤会报 `Windows Subsystem for Linux has no installed distributions`。

2. **重启电脑。** 这是必需步骤，不是条件步骤。`wsl --install` 启用的 Windows 功能必须重启才生效，而且 Windows 不一定会提示你。如果命令输出 `The operation completed successfully`，现在就重启。

   重启后，Ubuntu 会打开并要求创建用户名和密码。输入密码时不显示字符，这是正常现象。

3. **安装 Docker 前先验证 WSL2。** 在 PowerShell 中执行：

   ```powershell
   wsl --list --verbose
   ```

   应看到 `Ubuntu`，其 `STATE` 为 `Running`（或 `Stopped`），且 `VERSION` 为 `2`。如果列表为空，重复步骤 1 并确认已重启。如果 `VERSION` 是 `1`，运行 `wsl --set-version Ubuntu 2`。

4. **提高 WSL2 内存上限**：WSL2 默认使用宿主机 50% 内存，对重数据 notebook 可能不足。创建或编辑 `%USERPROFILE%\.wslconfig`：

   ```ini
   [wsl2]
   memory=12GB
   swap=4GB
   ```

   然后在 PowerShell 中执行 `wsl --shutdown` 重启 WSL，再重新打开终端。

5. **从 [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/) 安装 Docker Desktop**

   只有在 `wsl --list --verbose` 显示 `VERSION 2` distribution 后再安装。Docker Desktop 如果连接到未正常工作的 WSL2 backend，会无限卡在 "Starting the Docker Engine…"。

   - 确认 Settings -> General 中 "Use WSL 2 based engine" 已勾选。
   - 在 Settings -> Resources -> WSL Integration 中启用你的 Ubuntu distribution。
   - 在 Settings -> Resources 中分配至少 8 GB memory 和 60 GB disk。

6. **验证 Docker Desktop 集成**：打开 WSL Ubuntu 终端并执行：

   ```bash
   docker version
   ```

   如果失败并显示 "Cannot connect to the Docker daemon"，说明 Docker Desktop 的 WSL integration 没有为你的 distribution 启用。检查上面的步骤 5。

7. **在 WSL 中 clone**（不要放在 Windows drives 上，速度会快很多）：

   ```bash
   cd ~
   git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
   cd machine-learning-for-trading
   cp .env.example .env
   docker compose pull ml4t
   ```

**重要**：始终从 WSL 终端（Ubuntu）内部运行 `docker` 命令，不要从 Windows PowerShell 或 Command Prompt 运行。Docker Desktop 会把 Docker socket 暴露给 WSL distributions，但 Windows 中的 Docker CLI 行为可能不同。

**提示**：把仓库放在 WSL 的 `~/machine-learning-for-trading`，不要放在 `/mnt/c/...`。Windows 文件系统（`/mnt/c/`）因为 9P protocol bridge 会慢很多。可通过 Windows Explorer 的 `\\wsl$\Ubuntu\home\<username>\machine-learning-for-trading` 访问 WSL 文件。

### macOS（Intel 与 Apple Silicon）

1. 从 [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/) 安装 Docker Desktop。
   - 选择正确芯片：**Intel** 或 **Apple chip**
   - 推荐资源：4+ CPUs、8+ GB memory、64+ GB disk

2. **仅 Apple Silicon**：在 Docker Desktop Settings -> General 中启用 **Use Rosetta for x86_64/amd64 emulation**（只在使用 `ml4t-py312` 镜像时需要，多数读者不会使用）。

3. **Clone 并拉取镜像**：

   ```bash
   git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
   cd machine-learning-for-trading
   cp .env.example .env
   docker compose pull ml4t
   ```

---

## GPU 支持（NVIDIA）

GPU 加速主要有利于深度学习章节（Ch05、Ch10、Ch13、Ch14、Ch21）。需要支持 CUDA 的 NVIDIA GPU。

### 要求

- NVIDIA GPU（GTX 1060 或更高）
- NVIDIA Driver 525+（用于 CUDA 12.x）
- Linux（原生）或 Windows 11（WSL2）
- macOS 不支持

### Ubuntu：安装 nvidia-container-toolkit

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update && sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### Windows WSL2

如果 Windows 已安装 NVIDIA Driver 525+，并且 Docker Desktop 使用 WSL2 backend，GPU passthrough 会自动工作。

### 验证并运行

```bash
# 验证 GPU 可见
docker compose --profile gpu run --rm ml4t-gpu python -c \
  "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
# 应输出：CUDA: True

# 使用 GPU 运行
docker compose --profile gpu run --rm ml4t-gpu python 13_dl_time_series/01_core_architectures.py
```

---

## 存储基准（第 2 章）

第 2 章包含文件格式和数据库的存储基准。

```bash
# 拉取 benchmark 镜像
docker compose pull benchmark

# 启动数据库服务
docker compose --profile benchmark up -d timescaledb clickhouse questdb influxdb

# 等待数据库健康
docker compose --profile benchmark ps

# 运行 benchmark
docker compose --profile benchmark run --rm benchmark \
  python 02_financial_data_universe/21_storage_benchmark_database.py

# 完成后停止数据库
docker compose --profile benchmark down
```

---

## Py312 镜像（特定 Notebook）

少量 notebook 需要 Python 3.12 库，这些库在 Python 3.14 上不可用：

| Notebook | 依赖库 | 章节 |
|----------|---------|---------|
| `01_timegan`, `03_sigcwgan_signatures`, `07_dp_gan` | signatory；PyTorch 在 Python 3.14 下存在 CUDA 问题 | Ch05 |
| `06_path_signatures`, `12_wasserstein_regimes` | signatory、esig | Ch09 |
| `01_word2vec`, `02_asset_embeddings`, `03_sentiment_evolution` | gensim | Ch10 |
| `10_shap_nlp_sentiment` | PyTorch CUDA 问题与 shap | Ch12 |
| `06_conditional_autoencoder` | PyTorch CUDA 问题与 shap | Ch14 |
| `06_fed_announcement_bsts` | tfcausalimpact（TFP BSTS） | Ch15 |
| `05_deep_hedging_pfhedge` | pfhedge（未维护，numpy<2） | Ch21 |

```bash
# 仅 x86 系统（Linux、Windows WSL2、macOS Intel）
docker compose --profile py312 pull py312
docker compose --profile py312 run --rm py312 python 05_synthetic_data/03_sigcwgan_signatures.py
```

**Apple Silicon**：这些 notebook 无法原生运行。请在 Jupyter 或 GitHub 上查看已预执行的 `.ipynb` 文件。

---

## 故障排除

### Docker Desktop 卡在 "Starting the Docker Engine…"（Windows）

检查 Docker Desktop 窗口底部状态栏。如果显示 `RAM 0.00 GB` 和 `CPU 0.00%`，说明 engine 的虚拟机从未启动，原因更可能是 WSL2 backend，而不是 Docker 本身。按如下顺序处理：

1. **Firmware 中虚拟化关闭。** Task Manager -> Performance -> CPU -> *Virtualization*。如果显示 Disabled，在 BIOS/UEFI 中启用 Intel VT-x / AMD-V。见上方 [Windows setup](#windows-11-wsl2) 的步骤 0。
2. **等待重启。** 如果运行过 `wsl --install` 但没有重启，现在重启。
3. **没有 Linux distribution。** 在 PowerShell 运行 `wsl --list --verbose`。如果输出 `has no installed distributions`，运行 `wsl --install -d Ubuntu` 并重启。
4. **未选择 WSL2 backend。** Docker Desktop -> Settings -> General -> "Use the WSL 2 based engine"。

然后完全退出 Docker Desktop（右键托盘图标 -> Quit），再重新启动。

### 无法连接 Docker daemon（`Cannot connect to Docker daemon`）

- **Linux**：`sudo systemctl start docker && sudo systemctl enable docker`
- **Windows/macOS**：确认 Docker Desktop 正在运行（系统托盘 / 菜单栏）
- **Windows WSL2**：确认你是在 WSL 终端运行，而不是 PowerShell。验证集成：Docker Desktop -> Settings -> Resources -> WSL Integration -> 启用你的 Linux 发行版

### 内存不足或容器被杀（WSL2）

WSL2 默认使用宿主机 50% 内存。大型 notebook（Ch13 deep learning、case study pipelines）可能超过该限制。编辑 `%USERPROFILE%\.wslconfig`：

```ini
[wsl2]
memory=12GB
swap=4GB
```

然后在 PowerShell 中执行 `wsl --shutdown` 并重新打开终端。

### Linux 上 "Permission denied"

```bash
sudo usermod -aG docker $USER
# 注销并重新登录
```

### Apple Silicon 上运行缓慢

如果容器很慢，检查是否在 x86 emulation 下运行：

```bash
docker compose run --rm ml4t uname -m
# 应输出：aarch64（native），而不是 x86_64（emulated）
```

如果看到 `x86_64`，镜像可能没有 arm64 variant。`ml4t` 和 `benchmark` 镜像都有原生 arm64 builds。

### "No space left on device"

```bash
docker system prune -a    # 删除未使用镜像/容器
docker system df           # 检查空间占用
```

### Build 因网络错误失败

```bash
# 在代理环境中：
export HTTP_PROXY=http://proxy:port
export HTTPS_PROXY=http://proxy:port
docker compose pull ml4t
```

---

## 使用 uv 本地安装（Docker 替代方案）

推荐 Docker，因为它保证环境一致。但如果你更偏好本地 Python 环境，例如为了更快迭代、IDE 集成，或无容器开销地使用 GPU，[uv](https://docs.astral.sh/uv/) 可以处理从 Python 安装到依赖解析的全部工作。

### uv 做什么

`uv` 是用 Rust 编写的快速 Python 包管理器。它用一个工具替代 `pip`、`venv`、`pip-tools` 和 `pyenv`。运行 `uv sync` 时，它会：

1. 读取 `pyproject.toml` 中的依赖规格。
2. 读取 `uv.lock` 中的精确 pinned versions（跨机器可复现）。
3. 在 `.venv/` 中创建虚拟环境。
4. 安装全部包，包括带 CUDA 支持的 PyTorch。

### 设置

```bash
# 安装 uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 克隆并进入仓库
git clone https://github.com/stefan-jansen/machine-learning-for-trading.git
cd machine-learning-for-trading

# 安装全部依赖（创建 .venv/，安装约 300 个包）
uv sync

# 复制环境模板并添加 API keys
cp .env.example .env
# 编辑 .env；API key 说明见 data/README.md

# 验证
uv run python -c "import polars, torch, lightgbm; print('Ready')"
```

### pyproject.toml 如何工作

仓库根目录的 `pyproject.toml` 定义全部 Python 依赖：

- **数据科学基础库**：NumPy、SciPy、Pandas、Polars、PyArrow
- **可视化**：Plotly、Matplotlib、Seaborn
- **机器学习**：scikit-learn、XGBoost、LightGBM、CatBoost、Optuna、SHAP
- **深度学习**：PyTorch 2.x（Linux/Windows 上带 CUDA 12.8）
- **NLP**：Hugging Face Transformers、sentence-transformers、FinBERT
- **ML4T 工具库**：ml4t-data、ml4t-engineer、ml4t-models、ml4t-diagnostic、ml4t-backtest、ml4t-live（从 PyPI 安装）

Lockfile `uv.lock` 把每个传递依赖 pin 到精确版本，因此无论何时安装，`uv sync` 都会生成同一环境。

### 本地安装无法运行什么

少数 notebook 需要 Docker，因为其依赖没有 Python 3.14 wheel，或需要外部服务：

| Notebook | 原因 | Docker 镜像 |
|----------|------|--------------|
| Ch05 `03_sigcwgan_signatures` | signatory 需要 Python 3.12 | py312 |
| Ch09 `06_path_signatures` | esig 需要 Python 3.12 | py312 |
| Ch10 `01-03`（word2vec、embeddings、sentiment） | gensim 需要 Python 3.12 | py312 |
| Ch12 `10_shap_nlp_sentiment` | PyTorch 在 Python 3.14 下存在 CUDA 问题，并依赖 shap | py312 |
| Ch14 `06_conditional_autoencoder` | PyTorch 在 Python 3.14 下存在 CUDA 问题，并依赖 shap | py312 |
| Ch15 `06_fed_announcement_bsts` | tfcausalimpact 需要 Python 3.12 | py312 |
| Ch21 `05_deep_hedging_pfhedge` | pfhedge 需要 numpy<2 | py312 |
| Ch02 `21_storage_benchmark_database` | 需要数据库服务 | benchmark |

即使你的主工作流是本地环境，遇到这些 notebook 时也应使用 `docker compose` 和相应 profile。

### 本地环境使用 GPU

安装 CUDA drivers 后，PyTorch 会自动检测 NVIDIA GPU。无需特殊配置：

```bash
uv run python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

GPU 密集 notebook（Ch05 GANs、Ch13 deep learning、Ch14 autoencoders、Ch21 RL）会从 GPU 受益，但全部都包含降低参数后的 CPU fallback。

---

## 下一步

- [Running Notebooks](running-notebooks.md)：如何执行 notebook、Papermill test mode 和案例研究 pipeline
- [Data Guide](../data/README.md)：下载所需数据集
