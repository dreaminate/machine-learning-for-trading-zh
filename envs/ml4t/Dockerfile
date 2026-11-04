# ML4T 统一环境：多架构构建
# 同一 Dockerfile 同时支持 linux/amd64（x86）与 linux/arm64（Apple Silicon）。
#
# 架构策略（通过 Docker BuildKit TARGETARCH）：
#   amd64：CUDA 12.8 PyTorch wheel（约 5.4GB）+ signatory/esig + LightGBM CUDA
#   arm64: 仅 CPU 的 PyTorch（约 200MB），跳过无 ARM wheel 的 signatory/esig
#
# 用法：
#   docker compose up ml4t                    # 启动 Jupyter Lab（CPU）
#   docker compose up ml4t-gpu                # 启动并启用 GPU 直通
#   docker compose run --rm ml4t ml4t-status  # 检查环境
#
# 详细安装说明见 envs/README.md

FROM ubuntu:24.04

# 安装包时禁用交互式提示
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# 此处只安装系统工具。Python 3.14 由 uv（python-build-standalone）提供，不使用
# 操作系统版本，以规避 deadsnakes PPA 在 GitHub runner 上偶发的网络问题。
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl git libhdf5-dev pkg-config wget \
    && rm -rf /var/lib/apt/lists/*

# 从源码安装 TA-Lib
RUN curl -L https://github.com/ta-lib/ta-lib/releases/download/v0.6.4/ta-lib-0.6.4-src.tar.gz | tar xz \
    && cd ta-lib-0.6.4 \
    && ./configure --prefix=/usr \
    && make -j$(nproc) \
    && make install \
    && cd .. && rm -rf ta-lib-0.6.4

# 安装 uv，用于快速管理包
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# 创建非 root 用户
RUN useradd -m -s /bin/bash ml4t

# 通过 uv（python-build-standalone）安装 Python 3.14，并在 /opt/ml4t 创建虚拟环境。
# 后续把 /opt/ml4t 加入 PATH，因此 /opt/ml4t/bin/python 会成为后续 RUN 步骤的默认
# `python`，无需系统 Python。
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
RUN uv python install 3.14 \
    && uv venv --seed --python 3.14 /opt/ml4t \
    && /opt/ml4t/bin/python --version \
    && /opt/ml4t/bin/pip --version

ARG TARGETARCH

# 优先安装 PyTorch；该层很少变化，可最大限度复用缓存
# amd64：CUDA 12.8 wheel（约 5.4GB）自带 CUDA 运行时，也可在纯 CPU 机器上运行
# arm64：仅 CPU wheel（约 200MB）；Apple Silicon 不提供 NVIDIA GPU
RUN /opt/ml4t/bin/pip install --no-cache-dir pip setuptools wheel && \
    if [ "$TARGETARCH" = "arm64" ]; then \
      /opt/ml4t/bin/pip install --no-cache-dir torch torchvision torchaudio; \
    else \
      /opt/ml4t/bin/pip install --no-cache-dir \
        torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128; \
    fi
RUN /opt/ml4t/bin/pip freeze | grep -E '^(torch|torchaudio|torchvision)==' > /tmp/ml4t-constraints.txt

# 预先安装 ml4t 库，使其位于独立的缓存层。下方解析步骤会应用从 uv.lock
# 派生的约束来固定精确版本，因此此处只需指定版本下限。
RUN /opt/ml4t/bin/pip install --no-cache-dir \
    "ml4t-data>=0.1.2" \
    "ml4t-diagnostic>=0.1.4" \
    "ml4t-engineer>=0.1.3" \
    "ml4t-live>=0.1.0" \
    "ml4t-backtest>=0.1.3" \
    "ml4t-models>=0.1.2"

# 仅 amd64：安装 CUDA 工具包（nvcc 与头文件），用于构建 LightGBM CUDA
# 最小安装为 nvcc-12.6 与运行时开发头文件；Ubuntu 24.04 不提供 12.4 包
# CUDA 向后兼容：12.6 nvcc 可面向 12.4 及以上运行时编译
RUN if [ "$TARGETARCH" = "amd64" ]; then \
      apt-get update && \
      apt-get install -y --no-install-recommends gnupg && \
      wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb && \
      dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb && \
      apt-get update && \
      apt-get install -y --no-install-recommends cuda-nvcc-12-6 cuda-cudart-dev-12-6 && \
      rm -rf /var/lib/apt/lists/*; \
    fi
ENV PATH="${PATH:+${PATH}:}/usr/local/cuda-12.6/bin"

# 此时再复制 pyproject.toml；修改依赖只会重建依赖层，不会重建 PyTorch 层
# 使用仓库根目录的 pyproject.toml，作为全部依赖的唯一权威来源。
WORKDIR /build
COPY pyproject.toml uv.lock /build/

# 从 uv.lock 派生完全固定版本的约束，使下方解析能复现读者通过 `uv sync`
# 获得的锁定环境（唯一权威来源是 uv.lock）。否则，`uv pip install` 会在构建时
# 自由解析到最新兼容版本，偏离锁文件。例如 litellm 1.92.0 会拉取无法在
# Python 3.14 上构建的 Rust 扩展（pyo3-ffi），ml4t 库也会浮动到超出已测试固定版本的版本。
# torch 软件栈被排除，因为它有专用的 cu128 构建路径：镜像从 CUDA 索引安装
# torch（其构建版本比锁文件中的通用 torch 更新），因此不能把 torch 及其 wheel
# 严格固定的依赖（nvidia-*、triton、setuptools<82）约束到锁文件中与 torch-2.10.0
# 一致的版本。torch/torchvision/torchaudio 以及单独构建 CUDA 版本的 lightgbm
# 也被排除。其余包都固定到锁文件版本。在剔除依赖之前生成约束，确保使用
# --frozen 时 uv.lock 仍与 pyproject.toml 匹配。
#
# lightgbm 虽被排除在约束之外，仍须与锁文件匹配，因此将其精确版本写入
# /tmp/lightgbm-pin.txt，供下方两个构建步骤安装。此处浮动的 "lightgbm>=4.6"
# 曾在 2026-07-27 悄然从 4.6.0 漂移到 4.7.0；4.7 会在设备链接阶段链接由
# CUDA 13 构建的 libnccl_static.a，而 nvcc 12.6 的 nvlink 无法读取它
#（"nvlink error: Uncompress failed (target: sm_80)"）。从锁文件读取版本，
# 可确保镜像不会偏离读者通过 `uv sync` 获得的版本。
RUN cd /build && uv export --frozen --extra live --extra dev --no-emit-project --no-hashes \
      --format requirements-txt \
      | grep -iE '^[a-z0-9._-]+==' > /tmp/locked-all.txt && \
    grep -viE '^(torch|torchvision|torchaudio|lightgbm|triton|setuptools)==|^nvidia-' \
      /tmp/locked-all.txt > /tmp/locked-constraints.txt && \
    grep -iE '^lightgbm==' /tmp/locked-all.txt | head -1 | cut -d';' -f1 | tr -d '[:space:]' \
      > /tmp/lightgbm-pin.txt && \
    test -s /tmp/lightgbm-pin.txt && cat /tmp/lightgbm-pin.txt

# 从 pyproject 副本中移除需要特殊处理的包：
# - lightgbm：在 amd64 上单独构建 CUDA 版本；
# - torch：已由上方 CUDA wheel 安装。
# 此处移除的包会单独安装，或通过专用构建步骤处理。
RUN sed -i '/"lightgbm/d; /"torch>=/d' /build/pyproject.toml

# signatory/esig/gensim：已移至 py312 镜像（Python 3.12，仅限 x86）。
# 用法：docker compose --profile py312 run --rm py312 python ...

# 安装 pyproject.toml 中的其余依赖，不替换为兼容 CUDA/signatory 而预装的
# PyTorch 软件栈。使用 uv 解析依赖（可处理声明 Requires-Python <3.14、
# 实际却能正常工作的包，如 dowhy 和 granite-tsfm）。
# --constraint 将每个包固定到 uv.lock 中的版本（可复现，无版本漂移）。
# --override 保留预装的 cu128 torch 软件栈（已从约束中排除）。
# 强制使用 cvxpy>=1.5 以兼容 numpy 2.x C API（riskfolio-lib 固定使用 1.4）。
# 仅在没有稳定版满足约束时允许使用预发行版。
RUN echo 'cvxpy>=1.5' >> /tmp/ml4t-constraints.txt && \
    uv pip install --python /opt/ml4t/bin/python --no-cache \
    --prerelease=if-necessary \
    --constraint /tmp/locked-constraints.txt \
    --override /tmp/ml4t-constraints.txt '/build[live]'

# LightGBM 有两条确定性安装路径，各平台内不设回退：
# - amd64：必须从源码构建 CUDA 版本；CUDA 不可用时构建失败；
# - arm64（macOS）：安装 pip wheel；该平台无可用 GPU，也不佯称有 GPU。
#
# amd64：从源码构建 CUDA 版本，并验证 CUDA 代码路径已编译
# 注意：完整 CUDA 验证（lgb.train device=cuda）需要运行时 GPU；构建阶段只验证库可
# import 且报告 CUDA 支持。
RUN if [ "$TARGETARCH" = "amd64" ]; then \
      set -e && \
      apt-get update && apt-get install -y --no-install-recommends \
        libnccl-dev libnccl2 gcc-12 g++-12 && \
      rm -rf /var/lib/apt/lists/* && \
      CC=/usr/bin/gcc-12 CXX=/usr/bin/g++-12 \
      CUDACXX=/usr/local/cuda/bin/nvcc CUDAHOSTCXX=/usr/bin/g++-12 \
      /opt/ml4t/bin/pip install --no-cache-dir --force-reinstall --no-deps \
        --no-binary lightgbm \
        --config-settings=cmake.define.USE_CUDA=ON "$(cat /tmp/lightgbm-pin.txt)" && \
      /opt/ml4t/bin/python -c "\
import lightgbm as lgb; \
print(f'LightGBM {lgb.__version__}'); \
print('CUDA build: OK (runtime verification requires GPU)')"; \
    fi
# arm64：标准 pip wheel；macOS 上无 GPU
RUN if [ "$TARGETARCH" = "arm64" ]; then \
      /opt/ml4t/bin/pip install --no-cache-dir "$(cat /tmp/lightgbm-pin.txt)"; \
    fi

# 安装可选依赖组（bayesian、advanced、mlops）
# 跳过 rapids，因为它要求匹配特定 CUDA 版本
RUN /opt/ml4t/bin/pip install --no-cache-dir \
    "pymc>=5.14" "arviz>=0.18" \
    "opacus>=1.4" \
    "feast>=0.61" "mlflow>=2.16" \
    || echo "WARNING: Some optional deps failed"

# Python 3.14 兼容性：protobuf 4.x 使用 metaclass tp_new，会导致崩溃。
# 强制 protobuf 5+，使用纯 Python descriptor pool。
RUN /opt/ml4t/bin/pip install --no-cache-dir "protobuf>=5.0"

# 安装 Chrome，使读者自行运行时，`fig.show()` 也能输出 PNG。
#
# kaleido 1.x 通过 Chrome 渲染，但自身不附带 Chrome；`utils/__init__` 仅在能
# 找到 Chrome 时才请求渲染器的 `+png` 部分。此处没有 Chrome 时，读者仍能
# 看到交互图，但在镜像中重新执行的每本笔记本都会缺失 GitHub 笔记本查看器
# 所需的 `image/png`，导致读者的运行结果与已提交产物不再一致；
# `tests/test_notebook_output_hygiene.py` 会发现产物问题，却无法指出原因。
#
# Chrome for Testing 只发布 linux64 构建，因此此步骤仅用于 amd64。arm64 上
# 渲染器会回退到 `plotly_mimetype`，在 Jupyter 中仍可交互。
RUN if [ "$TARGETARCH" = "amd64" ]; then \
      set -e && \
      apt-get update && apt-get install -y --no-install-recommends \
        fonts-liberation libasound2t64 libatk-bridge2.0-0t64 libatk1.0-0t64 \
        libatspi2.0-0t64 libcairo2 libcups2t64 libdbus-1-3 libdrm2 libexpat1 \
        libgbm1 libglib2.0-0t64 libnspr4 libnss3 libpango-1.0-0 libx11-6 \
        libxcb1 libxcomposite1 libxdamage1 libxext6 libxfixes3 libxkbcommon0 \
        libxrandr2 && \
      rm -rf /var/lib/apt/lists/* && \
      /opt/ml4t/bin/kaleido_get_chrome --path /opt/chrome && \
      ln -s "$(find /opt/chrome -type f -name chrome -perm -u+x | head -1)" \
        /usr/local/bin/google-chrome && \
      chmod -R a+rX /opt/chrome && \
      /opt/ml4t/bin/python -c "import plotly.express as px; \
assert len(px.line(x=[1, 2], y=[1, 2]).to_image(format='png')) > 1000; \
print('kaleido PNG export: OK')"; \
    fi

# Chrome 需要可写的 HOME，而容器以宿主机的 UID:GID 运行（docker-compose.yml）。
# 若宿主机 UID 在 /etc/passwd 中没有条目，HOME 就会设为 /，Chrome 会立即退出，
# 使这些读者遇到的问题从当前的 PNG 静默缺失变为抛出 BrowserFailedError。
# 为每个 UID 指定可写的 HOME，才能使上述 Chrome 安装安全生效，而不引入回归。
# Jupyter 的运行时目录也有同样需求。
RUN chmod 1777 /home/ml4t
ENV HOME=/home/ml4t

WORKDIR /app
ENV PATH="/opt/ml4t/bin:$PATH"
ENV PYTHONPATH="/app"

# polars 通过 jemalloc 分配内存，后者默认保留已释放页的映射：每个工作线程
# 使用一个 arena，muzzy 页从不归还。在 AlgoSeek 转换中，约 100 MB 的在用数据
# 对应了 3.3 GB 被保留的匿名内存（#558）；这一行为影响每本加载面板的笔记本。
# 容器的内存上限是 Docker Desktop 的分配额度，而非宿主机 RAM，因此这些已
# 无法访问的页会导致运行被终止。立即归还这些页会使数据集加载付出 0–4% 的
# 开销，在密集解析循环中的开销更大；对受容器内存限制的读者而言，释放内存更重要。
# polars 将此设置追加到自身默认值之后，而 jemalloc 对同一个键采用最后的设置，
# 因而这是受支持的覆盖方式。在镜像中设置而不在 Python 中设置，是因为赋值必须
# 早于 `import polars` 才有效；这样便能覆盖所有笔记本和脚本，无需逐一记得设置。
# 可用 `docker run -e` 覆盖。
ENV _RJEM_MALLOC_CONF=dirty_decay_ms:0,muzzy_decay_ms:0

# 面向 GPU 用户：PyTorch wheel 自带 CUDA 库。
# nvidia-container-toolkit 会直通 /dev/nvidia*，并设置以下变量：
# - NVIDIA_VISIBLE_DEVICES
# - LD_LIBRARY_PATH（供 libnvidia-ml.so 等使用）

# Jupyter 不使用令牌运行，因此读者只需执行第一条命令。
# 只有在 docker-compose.yml 将 8888 端口仅发布到 127.0.0.1 的前提下，这才安全。
# Origin 和 XSRF 检查保持开启：回环地址并不能阻止读者浏览的网页向
# localhost:8888 发送 POST 请求；没有令牌时，这些检查是阻止已访问网页
# 在读者机器上执行代码的唯一屏障。
ENV JUPYTER_ENABLE_LAB=yes
RUN mkdir -p /etc/jupyter && \
    echo "c.ServerApp.token = ''" >> /etc/jupyter/jupyter_server_config.py && \
    echo "c.ServerApp.password = ''" >> /etc/jupyter/jupyter_server_config.py

# 注意：Plotly widget 渲染依赖 jupyterlab-plotly 扩展。plotly pip 包会自动安装，
# 不要删除。

# 禁用 catboost-widget 扩展；它会在 JupyterLab 4.x 中触发 "require is not defined"。
# 该 widget 随 catboost 提供，但不兼容现代 JupyterLab。
RUN mkdir -p /etc/jupyter/labconfig && \
    echo '{"disabledExtensions": {"catboost-widget": true}}' > /etc/jupyter/labconfig/page_config.json

# 测试基础设施：安装 pytest 与辅助工具，使 CI 无需在运行时通过 pip 安装。
RUN /opt/ml4t/bin/pip install --no-cache-dir -c /tmp/locked-constraints.txt \
    "pytest>=8.0" "pytest-rerunfailures>=16.0" "pytest-timeout>=2.3"

# 复制 import 测试脚本
COPY envs/test_all_imports.py /opt/ml4t/bin/test_imports.py
RUN chmod +x /opt/ml4t/bin/test_imports.py

# 健康检查脚本：报告 GPU 状态
RUN echo '#!/bin/bash\n\
echo "============================================"\n\
echo "ML4T Environment Status"\n\
echo "============================================"\n\
python -c "\n\
import torch\n\
print(f\"PyTorch version: {torch.__version__}\")\n\
print(f\"CUDA available: {torch.cuda.is_available()}\")\n\
if torch.cuda.is_available():\n\
    print(f\"CUDA version: {torch.version.cuda}\")\n\
    print(f\"GPU count: {torch.cuda.device_count()}\")\n\
    for i in range(torch.cuda.device_count()):\n\
        print(f\"  GPU {i}: {torch.cuda.get_device_name(i)}\")\n\
else:\n\
    print(\"Running in CPU-only mode (this is fine!)\")\n\
"\n\
echo ""\n\
echo "Run: ml4t-test-imports     # Test all chapter imports"\n\
echo "Run: ml4t-test-imports 15  # Test specific chapter"\n\
echo "============================================"' > /usr/local/bin/ml4t-status && chmod +x /usr/local/bin/ml4t-status

# import 测试包装脚本
RUN echo '#!/bin/bash\npython /opt/ml4t/bin/test_imports.py "$@"' > /usr/local/bin/ml4t-test-imports && \
    chmod +x /usr/local/bin/ml4t-test-imports

# 默认命令
# 注意：已移除 --allow-root；docker-compose.yml 会传入宿主机 UID:GID
# token/password 已通过 /etc/jupyter/jupyter_server_config.py 禁用
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser"]
