<a id="installation-guide"></a>

# 安装指南

本指南带你配置 Docker，以运行 ML4T notebook。Docker Hub 上已有预构建镜像，因此几分钟内即可开始运行 notebook。

---

<a id="before-you-begin"></a>

## 开始之前

本指南中的每条命令都应输入到你自己电脑上的 **终端**，不是 GitHub 网站。GitHub 负责保存代码；终端是你让本机获取并运行代码的地方。

| 平台 | 如何打开终端 |
|----------|------------------------|
| **Windows** | 开始菜单 → 输入 `PowerShell` → 打开 *Windows PowerShell*。下面的某些步骤需要 *Run as administrator*（右键 → 以管理员身份运行）。PowerShell 只用于**设置 WSL2**；WSL2 运行后，本指南的其他命令都应输入到它提供的 **Ubuntu** 终端中，而非 PowerShell。 |
| **macOS** | Applications → Utilities → *Terminal* |
| **Linux** | `Ctrl+Alt+T`，或搜索 *Terminal* |

代码块中的命令应在终端提示符后逐行输入，然后按 Enter：

```bash
git clone https://github.com/dreaminate/machine-learning-for-trading-zh.git machine-learning-for-trading
```

命令参数要完全按原样输入。`--install` 是两个短横线紧跟单词，中间没有空格。`wsl -- install` 是另一条命令，不会得到你想要的结果。

如果提示 command not found，说明对应工具尚未安装。`git` 随 [Git for Windows](https://git-scm.com/download/win) 提供；macOS 可通过 Xcode command-line tools 安装（`xcode-select --install`）。

<a id="what-you-need-before-either-path"></a>

### 两种方案的前置要求

| | Docker 方案 | 本地 `uv` 方案 |
|---|---|---|
| `git` | 需要 | 需要 |
| Docker Desktop 或 Docker Engine | 需要 | 不需要 |
| **C/C++ 编译器和 Python 头文件** | 不需要，镜像已包含两者 | **需要** |
| 磁盘空间 | 约 13 GB 镜像 + 约 4 GB 数据 | 约 11 GB 环境 + 约 4 GB 数据 + 约 1 GB Git 历史 |

本地方案必须有编译器；缺少编译器是首次安装失败最常见的原因。锁定版本的程序包中，有十二个不提供 Python 3.14 wheel，因此 `uv` 会从源码构建它们；其中六个包含 C 或 C++ 代码（`scikit-learn`、`shap`、`hmmlearn`、`ruptures`、`econml`、`causalml`）。没有编译器时，`uv sync` 会停止并报错：

```
error: command 'c++' failed: No such file or directory
```

请先安装编译器：

```bash
sudo apt install build-essential python3-dev   # Ubuntu、Debian 和 WSL2 内部
xcode-select --install                         # macOS
```

**macOS 还需要 OpenMP 运行时；缺少它时，错误会出现在后续运行阶段，而非 `uv sync` 阶段。** LightGBM wheel 链接了 `libomp`，但 macOS 没有自带它，编译器工具也不会安装它。缺少该库时，环境仍能成功构建，但第 12 章会在首次导入时停止：

```
OSError: dlopen(.../lightgbm/lib/lib_lightgbm.dylib): Library not loaded: @rpath/libomp.dylib
```

支持的获取方式是 [Homebrew](https://brew.sh)，但全新 macOS 也没有预装它。如果 `brew` 不在 `PATH` 中，请先安装。安装程序只会打印 PATH 设置说明，而不会自动应用，因此还需按提示运行下面的 `eval`。此处给出 Apple Silicon 的路径（Intel 上为 `/usr/local/bin/brew`）：

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
eval "$(/opt/homebrew/bin/brew shellenv)"      # 将 brew 加入当前终端的 PATH
brew install libomp                            # macOS，两种芯片均适用
```

对于系统自带 `python3` 已为 3.14 或更新版本的发行版，`python3-dev` 是另一项必需依赖，Ubuntu 26.04 是首个这样的版本。只有已安装的解释器均不满足项目的最低版本要求时，`uv` 才会下载托管的 CPython；若系统解释器符合要求，`uv` 就会使用它构建，而 Debian 和 Ubuntu 提供的解释器不包含头文件。此时所有源码构建都会停止并报错：

```
fatal error: Python.h: No such file or directory
```

对于系统 Python 较旧的发行版，例如 Ubuntu 24.04，安装该包不会影响构建：`uv` 会获取自带头文件的 CPython。无论哪种情况，同时安装这两个包都是正确做法。

**只有 Docker 方案能避开这个问题**，因为镜像自带工具链。WSL2 不能避开它：WSL2 内的本地 `uv` 环境走的是 Linux 路径，因此需要与原生 Linux 相同的两个包。WSL2 避开的是完全无法正常完成的 *Windows* 构建，参见[平台支持](#platform-support)中的说明。

---

<a id="platform-support"></a>

## 平台支持

| 平台                | ml4t | py312  | Benchmark | GPU |
|-------------------------|:----:|:------:|:---------:|:---:|
| **Linux x86_64**        |  ✅  |   ✅   |    ✅     | ✅* |
| **Windows 11 (WSL2)**   |  ✅  |   ✅   |    ✅     | ✅* |
| **macOS Intel**         |  ✅  |   ✅   |    ✅     |  -  |
| **macOS Apple Silicon** |  ✅  |   †    |    ✅     |  -  |

\* 需要 NVIDIA GPU + nvidia-container-toolkit
† `ml4t-py312` 仅支持 amd64，没有 Apple Silicon 原生构建，需要通过 Rosetta 仿真运行，详见 [Py312 镜像](#py312-image-specific-notebooks)。

表格描述的是 **Docker 镜像**，它们可用于列出的四种平台。本地 `uv` 方案的支持范围更窄：可用于 Linux、Apple Silicon，以及 WSL2 内部（属于 Linux 路径），但不能用于 Intel Mac 或原生 Windows Python。

> **Windows：使用 WSL2，而非 PowerShell。** 无论选择 Docker 还是本地 `uv` 环境，Windows 上的所有运行都在 WSL2 内进行。不支持直接安装到 Windows Python 中，这样安装也无法工作：依赖解析会选择 `scikit-learn 1.6.1`，但它没有用于 Windows 的 Python 3.14 wheel；即使机器已经安装 Visual Studio Build Tools，从源码构建仍会中途失败。在 WSL2 内使用的是上述经过测试的 Linux 路径。

> **macOS：选择取决于芯片。** 在 **Apple Silicon** 上，使用本地 `uv` 环境，通过 Xcode command-line tools 进行原生构建。只有运行那十二个没有 arm64 构建的 `ml4t-py312` Notebook，或第 2 章的容器化数据库基准测试时，才有必要另外安装 Docker。在 **Intel Mac** 上，Docker 是唯一选择，因为 PyTorch 已停止发布 macOS x86_64 wheel，`uv sync` 会立即停止并报错：`Distribution torch==2.10.0 ... doesn't have a source distribution or wheel for the current platform`。这个问题无法靠调整配置绕过。参见 [macOS](#macos)。

<a id="which-image-do-i-need"></a>

### 我需要哪个镜像？

| 镜像 | 覆盖范围 | 平台 |
|-------|----------------|-----------|
| **ml4t** | 全部章节（Ch01-Ch27）+ 全部 9 个案例研究 | amd64 + arm64 |
| **ml4t-py312** | Ch05 NB01/03/07、Ch09 NB06/12、Ch10 NB01-03、Ch12 NB10、Ch14 NB06、Ch15 NB06（signatory、esig、gensim、tfcausalimpact） | 仅 amd64 |
| **benchmark** | 第 2 章存储基准测试（DuckDB、HDF5、数据库客户端） | amd64 + arm64 |
| **rapids** | 第 12 章 GBM GPU 基准测试（RAPIDS cuML、LightGBM CUDA） | amd64 + NVIDIA GPU |

**多数读者只需要 `ml4t`。** 其他镜像用于特定 notebook。

**Apple Silicon 用户**：`signatory` 和 `esig` 没有 ARM64 构建，因此 `ml4t-py312` Notebook 无法原生运行。它们均已预先执行；[Py312 镜像](#py312-image-specific-notebooks)一节介绍了如何阅读这些文件，以及如何通过 Rosetta 运行。书中的其他内容不需要这样处理。

---

<a id="quick-start-all-platforms"></a>

## 快速开始（所有平台）

```bash
# 1. 克隆仓库
git clone https://github.com/dreaminate/machine-learning-for-trading-zh.git machine-learning-for-trading
cd machine-learning-for-trading

# 2. 复制环境模板。默认值可以直接使用，开始时无需修改。
cp .env.example .env

# 3. 从 Docker Hub 拉取预构建镜像
docker compose pull ml4t

# 4. 确认安装：每个组件一行 PASS/FAIL，准备就绪时以状态 0 退出
docker compose run --rm ml4t python scripts/verify_installation.py

# 5. 启动 Jupyter Lab。它会持续占用这个终端，请保持运行。
docker compose up ml4t
```

然后在网页浏览器中打开 **http://localhost:8888**。这是浏览器地址，不是要在终端输入的命令；Windows 用户也应在常用的 Windows 浏览器中打开它，即使第 5 步是在 Ubuntu 内运行的。

**这样就完成了。** 无需构建，Docker 会拉取预构建镜像（x86 上约 12 GB，ARM64 上约 3 GB）。

如果希望运行单个 Notebook，而不打开 Jupyter，请指定其 `.py` 文件；下面这个会下载所需的因子数据，运行需要几分钟：

```bash
docker compose run --rm ml4t python 01_process_is_edge/factor_regimes.py
```

如果你更希望在本地构建，或需要修改环境：

```bash
docker compose build ml4t    # x86 约 45 分钟，ARM64 约 15 分钟
```

---

<a id="verify-your-installation"></a>

## 验证安装

这就是上述“快速开始”的第 4 步，两种方案使用相同的验证命令。打开 Notebook 前应先运行它，确认所有必需程序库均能导入，且运行环境配置正确。

```bash
# Docker（推荐）
docker compose run --rm ml4t python scripts/verify_installation.py

# 本地 uv
uv run python scripts/verify_installation.py
```

它会为每个组件打印一行 `PASS`/`FAIL`，包括核心程序库、PyTorch 与 CUDA、仓库根目录导入、绘图和数据路径，随后给出汇总。**如果每行都是 PASS，环境就准备好了。** 若某行显示 FAIL，会指出缺少的部分；参见下方[故障排查](#troubleshooting)。

---

<a id="platform-specific-setup"></a>

## 各平台设置

### Ubuntu / Linux

共有三步，其中第二步不是命令。请按顺序完成。

1. **安装 Docker Engine，并将当前用户加入 `docker` 组。** 两条命令都需要 `sudo`，因此会要求输入密码：
   ```bash
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker $USER
   ```

2. **注销桌面会话，再重新登录。** 这一步是必须的，不是建议，系统也不会主动提醒。组成员身份在会话启动时读取，因此刚才使用的 shell 仍未获得它；`newgrp docker` 只能解决当前这一个 shell 的问题。跳过此步是 Linux 安装失败最常见的原因，但错误提示并不直指原因：之后每条 `docker` 命令都会报 `permission denied while trying to connect to the docker API`，提示的是套接字权限，而非尚未生效的组成员身份。

3. **重新登录后打开终端，进行验证：**
   ```bash
   docker run --rm hello-world
   docker compose version
   ```
   继续之前，`hello-world` 必须打印 "Hello from Docker!"，`docker compose version` 必须打印版本号，而非报错。如果根本找不到 `docker compose`，请安装插件：`sudo apt install docker-compose-plugin`。

**Docker Desktop for Linux 是另一个产品**，这里不需要它。上面的 `get.docker.com` 脚本安装的是 compose 文件所使用的 Docker Engine。如果你已经在使用 Docker Desktop，可以保留它，命令相同。

### Windows 11 (WSL2)

Windows 上的 Docker Desktop 会在 WSL2 内运行引擎。WSL2 必须先正常工作，Docker Desktop 才能启动。因此请按顺序完成步骤 1-3，不要跳过重启。

0. **检查硬件虚拟化是否开启。** WSL2 不能在未启用虚拟化时运行，而某些机器默认关闭。按 `Ctrl+Shift+Esc` → *Performance* 选项卡 → *CPU*，查看 **Virtualization**。

   - **Enabled**：继续步骤 1。
   - **Disabled**：在 BIOS/UEFI 设置中开启。该选项通常叫 *Intel VT-x*、*AMD-V* 或 *Virtualization Technology*。进入设置的按键因厂商而异，常见为启动时按 `F2`、`F10` 或 `Del`。在这里显示 Enabled 之前，下面步骤都不会成功。

1. **安装 WSL2 和 Linux 发行版。** 以 **Administrator** 身份打开 PowerShell：

   ```powershell
   wsl --install -d Ubuntu
   ```

   两个短横线，中间没有空格：应为 `--install`，而非 `-- install`。保留 `-d Ubuntu`：没有这个参数，某些 Windows 版本只安装 WSL 运行时，完全不会安装 Linux 发行版。

   在从未安装过 WSL 的机器上，这次运行通常会启用 Windows 功能并安装 WSL 运行时，**但不会**安装 Ubuntu。它会打印 `Changes will not be effective until the system is rebooted`，而没有提及发行版。这是正常流程，第 3 步会完成后续安装。

2. **重启电脑。** 这是必须完成的步骤，不是视情况而定。`wsl --install` 会启用一个必须重启才生效的 Windows 功能，而 Windows 不一定主动提醒。如果命令打印了 `The operation completed successfully`，现在就重启。

   重启后不会自动打开任何程序。

3. **再次运行相同命令**，使用管理员 PowerShell：
   ```powershell
   wsl --install -d Ubuntu
   ```
   这次运行才会打印 `Downloading: Ubuntu`、`Installing: Ubuntu` 和 `Distribution successfully installed`。如果首次运行已安装 Ubuntu，这次会报告它已经安装，不作任何修改。

   然后从开始菜单打开 **Ubuntu**。首次启动会要求创建用户名和密码；输入密码时不回显字符，这是正常现象。

4. **安装 Docker 前先验证 WSL2。** 在 PowerShell 中运行：
   ```powershell
   wsl --list --verbose
   ```
   应看到 `Ubuntu` 的状态为 `STATE  Running`（或 `Stopped`），且为 `VERSION  2`。若出现 `Windows Subsystem for Linux has no installed distributions`，说明第 3 步未完成，请再运行一次。若 `VERSION` 为 `1`，运行 `wsl --set-version Ubuntu 2`。

5. **提高 WSL2 内存上限** *（可选：除非 Notebook 内存不足，否则跳过；多数章节使用默认值即可）*：WSL2 默认使用宿主机内存的 50%，可能不足以运行数据量大的 Notebook。`%USERPROFILE%\.wslconfig` 位于 **Windows** 用户主目录，因此请从 **Windows** PowerShell 创建它（普通窗口，不需要管理员身份），而非从 Ubuntu 内部创建。粘贴以下一行，使用建议的设置创建文件：
   ```powershell
   Set-Content -Path "$env:USERPROFILE\.wslconfig" -Value "[wsl2]`nmemory=12GB`nswap=4GB"
   ```
   写入的内容为：
   ```ini
   [wsl2]
   memory=12GB
   swap=4GB
   ```
   然后重启 WSL 使其生效：在 PowerShell 中运行 `wsl --shutdown`，再重新打开终端。

6. **安装 Docker Desktop。** 这是一个**通过浏览器下载的 Windows 程序**，不是在终端中输入的命令。在 Edge 或 Chrome 中打开 [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/)，点击 **Download for Windows**，运行下载的 `Docker Desktop Installer.exe`。**不要**把 `docker.com/...` 输入 PowerShell 或 Ubuntu 终端；这个地址是网页链接，不是命令。

   只有在 `wsl --list --verbose` 显示 `VERSION 2` 发行版后再安装。Docker Desktop 如果连接到未正常工作的 WSL2 后端，会一直停在 "Starting the Docker Engine…"。

   - 确认 Settings -> General 中 "Use WSL 2 based engine" 已勾选。
   - 在 Settings -> Resources -> WSL Integration 中启用你的 Ubuntu 发行版。
   - 在 Settings -> Resources 中分配至少 8 GB 内存和 60 GB 磁盘空间。

7. **验证 Docker Desktop 集成**：打开 WSL Ubuntu 终端并执行：
   ```bash
   docker version
   ```
   如果报错 "Cannot connect to the Docker daemon"，说明 Docker Desktop 没有为你的发行版启用 WSL 集成。请检查上面的第 6 步。

8. **在 WSL 中克隆**（不要放在 Windows 磁盘中，速度会快得多）：
   ```bash
   cd ~
   git clone https://github.com/dreaminate/machine-learning-for-trading-zh.git machine-learning-for-trading
   cd machine-learning-for-trading
   cp .env.example .env
   docker compose pull ml4t
   ```

**重要**：始终从 WSL 终端（Ubuntu）内部运行 `docker` 命令，不要从 Windows PowerShell 或 Command Prompt 运行。Docker Desktop 会将 Docker 套接字提供给 WSL 发行版，但 Windows 中的 Docker CLI 行为可能不同。

**提示**：将仓库放在 WSL 的 `~/machine-learning-for-trading`，不要放在 `/mnt/c/...` 下。WSL 通过 9P 协议桥接访问 Windows 磁盘，写入 512 MB 连续数据时耗时约为原来的 8 倍，创建两千个小文件时约为 240 倍，读取它们的元数据时约为 470 倍。`git clone` 和 `uv sync` 几乎全是小文件与元数据操作，因此读者实际承受的是后两个倍率。可在 Windows 文件资源管理器中，通过 `\\wsl$\Ubuntu\home\<username>\machine-learning-for-trading` 访问 WSL 文件。

### macOS

**Apple Silicon：使用本地 `uv` 方案，而非 Docker。** 主环境中的所有依赖要么提供 arm64 wheel，要么可像 Linux 上一样，通过 Xcode command-line tools 从源码构建；Docker 只会额外增加一个用不到的镜像。请转到[使用 uv 本地安装](#local-setup-with-uv-alternative-to-docker)，这是每次发布前在真实硬件上走通的路径。此类机器上仍有两项内容需要 Docker：十二个完全没有 arm64 构建的 `ml4t-py312` Notebook，详见 [Py312 镜像](#py312-image-specific-notebooks)；以及第 2 章比较容器化数据库的存储基准测试。其余内容均使用 `uv`。

以下内容均在 **Terminal**（Applications → Utilities → Terminal）中输入。其中两步不会在终端提示符返回时就完成，因此请按顺序执行，不要一次粘贴整个命令块。

1. 如果 `xcode-select -p` 尚未打印路径，**安装 Xcode command-line tools**：
   ```bash
   xcode-select --install
   ```
   这会**打开一个对话框**，并立即返回终端提示符，但下载仍在后台继续。点击 *Install*、接受许可，然后**等待对话框显示完成**，通常需要几分钟。在安装结束前执行后续步骤，会因为缺少编译器而使 `uv sync` 停在 `error: command 'c++' failed`。等 `xcode-select -p` 打印 `/Library/Developer/CommandLineTools` 后再继续。

2. 如果 `brew --version` 尚未打印版本号，**安装 Homebrew**。全新 macOS 未预装它，而下面的 `brew install` 需要它：
   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   eval "$(/opt/homebrew/bin/brew shellenv)"   # Intel 上为 /usr/local/bin/brew
   ```
   安装程序会要求输入密码，然后**打印 PATH 设置说明，但不会自动应用**；`eval` 就是它要求执行的命令，只会将 `brew` 加入当前 shell 的 `PATH`。

3. **安装 OpenMP 运行时。** macOS 不自带它，Xcode 工具也不会安装它；缺少该运行时时，环境虽然能成功构建，第 12 章却会在首次导入时报错：`Library not loaded: @rpath/libomp.dylib`：
   ```bash
   brew install libomp
   ```

4. **安装 `uv`，克隆仓库并构建环境：**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source $HOME/.local/bin/env    # 安装程序给出的命令；立即将 uv 加入当前终端的 PATH
   git clone https://github.com/dreaminate/machine-learning-for-trading-zh.git machine-learning-for-trading
   cd machine-learning-for-trading
   cp .env.example .env           # 默认值可以直接使用，开始时无需修改
   uv sync                        # 约 300 个包、约 11 GB；其中十二个从源码编译
   ```

5. **验证**，使用这个会给出 PASS 或 FAIL 的命令：
   ```bash
   uv run python scripts/verify_installation.py
   ```

**Intel Mac：Docker 是唯一的本地方案。** PyTorch 不发布 macOS x86_64 wheel，因此 `uv` 方案无法在该硬件上运行。`ml4t` 镜像为 amd64，可以运行，步骤如下：

1. **下载并安装 Docker Desktop。** 这是通过浏览器下载的 Mac 应用，不是命令。打开 [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/)，选择 **Intel chip** 版本并运行安装程序。在 Settings → Resources 中分配至少 4 个 CPU、8 GB 内存和 64 GB 磁盘空间；其中镜像加数据约占 17 GB。
2. **启动 Docker Desktop 并等待启动完成**，然后在 Terminal 中检查引擎已经运行，再继续。`docker version` 必须打印 **Server** 部分，而不只有 Client 部分：
   ```bash
   docker version
   ```
3. **克隆并拉取：**
   ```bash
   git clone https://github.com/dreaminate/machine-learning-for-trading-zh.git machine-learning-for-trading
   cd machine-learning-for-trading
   cp .env.example .env           # 默认值可以直接使用，开始时无需修改
   docker compose pull ml4t
   ```
4. **验证：**
   ```bash
   docker compose run --rm ml4t python scripts/verify_installation.py
   ```

如果这台机器的内存或磁盘空间紧张，使用 Linux 机器或云实例会更从容，操作仍按上述 Linux 路径进行。

---

<a id="gpu-support-nvidia"></a>

## GPU 支持（NVIDIA）

GPU 加速主要有利于深度学习章节（Ch05、Ch10、Ch13、Ch14、Ch21）。需要支持 CUDA 的 NVIDIA GPU。

<a id="requirements"></a>

### 要求

- NVIDIA GPU（GTX 1060 或更高）
- NVIDIA Driver 525+（用于 CUDA 12.x）
- Linux（原生）或 Windows 11（WSL2）
- macOS 不支持

<a id="ubuntu-install-nvidia-container-toolkit"></a>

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

如果 Windows 已安装 NVIDIA Driver 525+，并且 Docker Desktop 使用 WSL2 后端，GPU 直通会自动工作。

<a id="verify-and-run"></a>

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

<a id="storage-benchmarks-chapter-2"></a>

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

<a id="py312-image-specific-notebooks"></a>

## Py312 镜像（特定 Notebook）

少量 notebook 需要 Python 3.12 库，这些库在 Python 3.14 上不可用：

| Notebook | 依赖库 | 章节 |
|----------|---------|---------|
| `01_timegan`, `03_sigcwgan_signatures`, `07_dp_gan` | signatory、Python 3.14 上的 torch CUDA 缺陷 | Ch05 |
| `06_path_signatures` | signatory, esig | Ch09 |
| `01_word2vec`, `02_asset_embeddings`, `03_sentiment_evolution` | gensim | Ch10 |
| `10_shap_nlp_sentiment` | torch CUDA 缺陷 + shap | Ch12 |
| `06_conditional_autoencoder` | torch CUDA 缺陷 + shap | Ch14 |
| `06_fed_announcement_bsts` | tfcausalimpact (TFP BSTS) | Ch15 |

```bash
# x86（Linux、Windows WSL2、Intel Mac）可直接运行这些命令。
# Apple Silicon 需在每条命令前加 DOCKER_DEFAULT_PLATFORM=linux/amd64，见下文。
docker compose --profile py312 pull py312
docker compose --profile py312 run --rm py312 python 09_model_based_features/06_path_signatures.py
docker compose --profile py312 run --rm py312 \
  /opt/bsts/bin/python 15_causal_estimation/06_fed_announcement_bsts.py

# 对于六个标有 GPU 的 Notebook，在有 NVIDIA GPU 的机器上运行：
docker compose --profile py312-gpu run --rm py312-gpu \
  python 05_synthetic_data/03_sigcwgan_signatures.py
```

第 15 章 Notebook 06 使用独立的 `/opt/bsts` 解释器，避免其 NumPy 1 和 pandas 2.2 版本约束替换其他 py312 Notebook 所需的依赖。

`py312` 服务不预留 GPU，因此只要能运行 amd64 镜像就能使用。十一个 Notebook 中有六个标为 GPU，无论训练还是仅做推断，使用 GPU 都会更快：Ch05 的 `01_timegan`、`03_sigcwgan_signatures` 和 `07_dp_gan`，Ch10 的 `03_sentiment_evolution`，Ch12 的 `10_shap_nlp_sentiment`，以及 Ch14 的 `06_conditional_autoencoder`。`py312-gpu` 服务使用相同镜像，但挂载了 NVIDIA GPU，供这些 Notebook 使用。

**Apple Silicon**：这些 Notebook 没有 arm64 构建，且都已预先执行，因此预期使用方式是在 Jupyter 或 GitHub 中阅读 `.ipynb`；本地 `uv` 方案覆盖本书其余内容。如果仍希望执行它们，则需要 Docker，而上述 Apple Silicon 设置流程没有安装 Docker：

1. 从 [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/) 安装 Docker Desktop，选择 **Apple chip** 版本。
2. 启用 Settings → General → **Use Rosetta for x86_64/amd64 emulation**。
3. 在上述 **`py312`** 命令前加上 `DOCKER_DEFAULT_PLATFORM=linux/amd64`，例如 `DOCKER_DEFAULT_PLATFORM=linux/amd64 docker compose --profile py312 pull py312`。跳过 `py312-gpu` 命令：它会预留 NVIDIA 设备，而 Mac 没有这种设备，因此这里的全部十二个 Notebook 都通过仅支持 CPU 的服务运行。

运行速度取决于仿真性能。除第 2 章的数据库基准测试外，这是 Apple Silicon Mac 上唯一需要 Docker 的内容。

---

<a id="troubleshooting"></a>

## 故障排除

<a id="docker-desktop-hangs-on-starting-the-docker-engine-windows"></a>

### Docker Desktop 卡在 "Starting the Docker Engine…"（Windows）

检查 Docker Desktop 窗口底部状态栏。如果显示 `RAM 0.00 GB` 和 `CPU 0.00%`，说明引擎的虚拟机从未启动，原因更可能是 WSL2 后端，而不是 Docker 本身。按如下顺序处理：

1. **固件中关闭了虚拟化。** Task Manager → Performance → CPU → *Virtualization*。若显示 Disabled，在 BIOS/UEFI 中启用 Intel VT-x / AMD-V。参见上方 [Windows 设置](#windows-11-wsl2)的第 0 步。
2. **尚未重启。** 如果运行 `wsl --install` 后没有重启，现在就重启。
3. **没有 Linux 发行版。** 在 PowerShell 中运行 `wsl --list --verbose`。若打印 `has no installed distributions`，再次运行 `wsl --install -d Ubuntu`。对于已经重启的机器，第二次运行才会下载并安装 Ubuntu。
4. **未选择 WSL2 后端。** Docker Desktop → Settings → General → "Use the WSL 2 based engine"。

然后完全退出 Docker Desktop（右键托盘图标 -> Quit），再重新启动。

<a id="cannot-connect-to-docker-daemon"></a>

### 无法连接 Docker daemon（Cannot connect to Docker daemon）

- **Linux**：`sudo systemctl start docker && sudo systemctl enable docker`
- **Windows/macOS**：确认 Docker Desktop 正在运行（系统托盘 / 菜单栏）
- **Windows WSL2**：确认你是在 WSL 终端运行，而不是 PowerShell。验证集成：Docker Desktop -> Settings -> Resources -> WSL Integration -> 启用你的 Linux 发行版

<a id="out-of-memory-or-container-killed-wsl2"></a>

### 内存不足或容器被杀（WSL2）

WSL2 默认使用宿主机 50% 的内存。大型 Notebook（第 13 章深度学习、案例研究流水线）可能超过该限制。编辑 `%USERPROFILE%\.wslconfig`：

```ini
[wsl2]
memory=12GB
swap=4GB
```

然后在 PowerShell 中执行 `wsl --shutdown` 并重新打开终端。

<a id="permission-denied-on-linux"></a>

### Linux 上 "Permission denied"

```bash
sudo usermod -aG docker $USER
# 注销并重新登录
```

<a id="slow-on-apple-silicon"></a>

### Apple Silicon 上运行缓慢

如果容器很慢，检查是否在 x86 仿真模式下运行：

```bash
docker compose run --rm ml4t uname -m
# 应输出：aarch64（原生），而不是 x86_64（仿真）
```

如果看到 `x86_64`，镜像可能没有 arm64 版本。`ml4t` 和 `benchmark` 镜像都有原生 arm64 构建。

### "No space left on device"

```bash
docker system prune -a    # 删除未使用镜像/容器
docker system df           # 检查空间占用
```

<a id="build-fails-with-network-errors"></a>

### 构建因网络错误失败

```bash
# 在代理环境中：
export HTTP_PROXY=http://proxy:port
export HTTPS_PROXY=http://proxy:port
docker compose pull ml4t
```

### "Kaleido requires Google Chrome to be installed"

Notebook 会自动选择 Plotly 渲染器；缺少 Chrome 时不再请求静态 PNG，因此不应再出现此错误。如果你使用旧镜像，可以拉取当前镜像，或显式指定渲染器：

```bash
docker compose pull ml4t
docker compose run --rm -e PLOTLY_RENDERER=json ml4t python case_studies/etfs/05_evaluation.py
```

*宿主机*是否安装 Chrome 与此无关：Notebook 在容器内运行，而镜像未包含 Chrome。

只有静态图像导出（`fig.write_image`、`fig.to_image`）才确实需要 Chrome。请安装到*正在运行*的容器中，因为 `docker compose run --rm` 会在容器退出时丢弃下载内容：

```bash
docker compose up -d ml4t
docker compose exec ml4t plotly_get_chrome -y
```

---

<a id="local-setup-with-uv-alternative-to-docker"></a>

## 使用 uv 本地安装（Docker 替代方案）

推荐 Docker，因为它保证环境一致。但如果你更偏好本地 Python 环境，例如为了更快迭代、IDE 集成，或无容器开销地使用 GPU，[uv](https://docs.astral.sh/uv/) 可以处理从 Python 安装到依赖解析的全部工作。

**Windows 用户应在 Ubuntu 终端中执行本节命令，而非 PowerShell。** WSL2 走的*就是* Linux 路径，以下每条命令都应在其中输入。不支持将 `uv` 安装到 Windows Python 中，该环境下也无法完成这组依赖的解析，参见[平台支持](#platform-support)。

<a id="what-uv-does"></a>

### uv 的作用

`uv` 是用 Rust 编写的快速 Python 包管理器。它用一个工具替代 `pip`、`venv`、`pip-tools` 和 `pyenv`。运行 `uv sync` 时，它会：

1. 读取 `pyproject.toml` 中的依赖规格。
2. 读取 `uv.lock` 中固定的精确版本（可跨机器复现）。
3. 在 `.venv/` 中创建虚拟环境。
4. 安装全部包，包括带 CUDA 支持的 PyTorch。

<a id="setup"></a>

### 设置

```bash
# 安装 uv：使用此安装程序，不要使用 `pip install uv`。多数当前系统未自带 `pip`，
# 或会报 `externally-managed-environment` 并拒绝安装。
curl -LsSf https://astral.sh/uv/install.sh | sh
# 安装程序将 uv 放在 ~/.local/bin，当前 shell 尚不知道这个位置。
# 立即加载，无需打开新终端：
source $HOME/.local/bin/env        # sh、bash、zsh；fish 使用 env.fish

# 克隆并进入仓库（历史记录约 0.9 GB）
git clone https://github.com/dreaminate/machine-learning-for-trading-zh.git machine-learning-for-trading
cd machine-learning-for-trading

# 安装所有依赖（创建 .venv/，安装约 300 个包，共约 11 GB）。
# 其中十二个包从源码编译，因此必须预先安装 C/C++ 编译器，
# 参见上方“两种方案的前置要求”。
uv sync

# 复制环境模板（默认值可以直接使用，开始时无需修改）
cp .env.example .env
# API 密钥是可选的，只有后续某些特定数据集需要。
# 当章节要求提供密钥时，再参阅 data/README.md。

# 验证：统一的 PASS/FAIL 检查，两种方案使用相同脚本
uv run python scripts/verify_installation.py

# 从仓库根目录启动 Jupyter Lab，并打开它打印的 URL
ML4T_DATA_PATH="${ML4T_DATA_PATH:-$PWD/data}" uv run jupyter lab
```

`uv sync` 会连同其他依赖一起安装 Jupyter Lab。`ML4T_DATA_PATH` 前缀为数据加载器提供绝对路径：Jupyter 会以各 Notebook 所在的章节文件夹作为工作目录；如果不设置，加载器就会在该文件夹中搜索，并报告数据集缺失。上述写法会保留你已导出的变量值，未设置时使用本仓库的 `data/`。

Jupyter 打印的地址带有新生成的访问令牌（`http://localhost:8888/lab?token=…`）。请打开完整地址；只打开 `http://localhost:8888` 会显示令牌输入提示。Windows 用户应在 WSL2 Ubuntu 终端中运行命令，再把 URL 粘贴到常用的 Windows 浏览器中；那里不会自动打开浏览器，WSL2 会转发 `localhost`。

<a id="how-pyprojecttoml-works"></a>

### pyproject.toml 的作用

仓库根目录的 `pyproject.toml` 定义全部 Python 依赖：

- **数据科学基础库**：NumPy、SciPy、Pandas、Polars、PyArrow
- **可视化**：Plotly、Matplotlib、Seaborn
- **机器学习**：scikit-learn、XGBoost、LightGBM、CatBoost、Optuna、SHAP
- **深度学习**：PyTorch 2.x（Linux/Windows 上带 CUDA 12.8）
- **NLP**：Hugging Face Transformers、sentence-transformers、FinBERT
- **ML4T 工具库**：ml4t-data、ml4t-engineer、ml4t-models、ml4t-diagnostic、ml4t-backtest、ml4t-live（从 PyPI 安装）

锁文件 `uv.lock` 将每个传递依赖固定到精确版本，因此无论何时安装，`uv sync` 都会生成相同环境。

<a id="what-local-setup-cannot-run"></a>

### 本地安装无法运行什么

少数 notebook 需要 Docker，因为其依赖没有 Python 3.14 wheel，或需要外部服务：

| Notebook | 原因 | Docker 镜像 |
|----------|--------|-------------|
| Ch05 `03_sigcwgan_signatures` | signatory 需要 Python 3.12 | py312 |
| Ch09 `06_path_signatures` | esig 需要 Python 3.12 | py312 |
| Ch10 `01-03`（word2vec、嵌入、情感分析） | gensim 需要 Python 3.12 | py312 |
| Ch12 `10_shap_nlp_sentiment` | Python 3.14 上的 torch CUDA 缺陷 + shap | py312 |
| Ch14 `06_conditional_autoencoder` | Python 3.14 上的 torch CUDA 缺陷 + shap | py312 |
| Ch15 `06_fed_announcement_bsts` | tfcausalimpact 需要 Python 3.12 | py312 |
| Ch02 `21_storage_benchmark_database` | 需要数据库服务 | benchmark |

即使主要在本地环境中工作，遇到这些 Notebook 时，也应使用 `docker compose` 和相应的 profile。

<a id="gpu-with-local-setup"></a>

### 本地环境使用 GPU

安装 CUDA 驱动后，PyTorch 会自动检测 NVIDIA GPU。无需特殊配置：

```bash
uv run python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

GPU 密集型 Notebook（Ch05 GAN、Ch13 深度学习、Ch14 自编码器、Ch21 RL）会从 GPU 中受益，但也都提供了缩减参数后的 CPU 运行方案。

---

<a id="next-steps"></a>

## 下一步

- [运行 Notebook](running-notebooks.md)：如何执行 Notebook、使用 Papermill 测试模式和案例研究流水线
- [数据指南](../data/README.md)：下载所需数据集
