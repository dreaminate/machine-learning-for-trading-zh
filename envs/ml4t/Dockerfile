# ML4T 统一环境：多架构构建
# 同一 Dockerfile 同时支持 linux/amd64（x86）与 linux/arm64（Apple Silicon）。
#
# 架构策略（通过 Docker BuildKit TARGETARCH）：
#   amd64：CUDA 12.8 PyTorch wheel（约 5.4GB）+ signatory/esig + LightGBM CUDA
#   arm64: 仅 CPU 的 PyTorch（约 200MB），跳过无 ARM wheel 的 signatory/esig
#
# 用法：
#   docker compose up ml4t                    # 启动 Jupyter Lab（CPU）
#   docker compose up ml4t-gpu                # 启用 GPU passthrough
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
# ``python``，无需系统 Python。
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
RUN uv python install 3.14 \
    && uv venv --seed --python 3.14 /opt/ml4t \
    && /opt/ml4t/bin/python --version \
    && /opt/ml4t/bin/pip --version

ARG TARGETARCH

# 优先安装 PyTorch；该层很少变化，可最大限度复用缓存
# amd64：CUDA 12.8 wheel（约 5.4GB）自带 CUDA runtime，也可在纯 CPU 机器上运行
# arm64：仅 CPU wheel（约 200MB）；Apple Silicon 不提供 NVIDIA GPU
RUN /opt/ml4t/bin/pip install --no-cache-dir pip setuptools wheel && \
    if [ "$TARGETARCH" = "arm64" ]; then \
      /opt/ml4t/bin/pip install --no-cache-dir torch torchvision torchaudio; \
    else \
      /opt/ml4t/bin/pip install --no-cache-dir \
        torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128; \
    fi
RUN /opt/ml4t/bin/pip freeze | grep -E '^(torch|torchaudio|torchvision)==' > /tmp/ml4t-constraints.txt

# 从 PyPI 安装 ml4t 库
# --pre 允许预发布版本
RUN /opt/ml4t/bin/pip install --no-cache-dir --pre \
    "ml4t-data>=0.1.0b15" \
    "ml4t-diagnostic>=0.1.0b19" \
    "ml4t-engineer>=0.1.0b8" \
    "ml4t-live>=0.1.0b3" \
    "ml4t-backtest>=0.1.0b16" \
    "ml4t-models>=0.1.0a1"

# 仅 amd64：安装 CUDA toolkit（nvcc 与 headers），用于构建 LightGBM CUDA
# 最小安装为 nvcc-12.6 与 runtime 开发头文件；Ubuntu 24.04 不提供 12.4 包
# CUDA 向后兼容：12.6 nvcc 可面向 12.4 及以上 runtime 编译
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
# 使用仓库根目录 pyproject.toml，作为全部依赖的 SSOT
WORKDIR /build
COPY pyproject.toml /build/

# 从 pyproject 副本中移除需要特殊处理的包：
# - lightgbm：在 amd64 上单独构建 CUDA 版本；
# - torch：已由上方 CUDA wheel 安装。
# 此处移除的包会单独安装，或通过专用构建步骤处理。
RUN sed -i '/"lightgbm/d; /"torch>=/d' /build/pyproject.toml

# signatory/esig/gensim 已迁移到 py312 镜像（Python 3.12，仅 x86）
# 用法：docker compose --profile py312 run --rm py312 python ...

# 安装 pyproject.toml 中的其余依赖，同时保留预装的 PyTorch 栈，满足 CUDA/signatory
# 兼容要求。使用 uv 解析依赖；它可处理 dowhy、granite-tsfm 等标记
# Requires-Python <3.14 但实际可用的包。
# --override 允许 uv 自由解析，同时保持 torch CUDA 版本固定。
# 强制 cvxpy>=1.5，以兼容 NumPy 2.x C API；riskfolio-lib 固定的是 1.4。
# --prerelease=if-necessary-or-explicit 与 uv.lock 使用的 [tool.uv] 策略一致，确保镜像
# 解析到测试所用的稳定版本，而非无必要的预发布版，例如 scipy 1.18rc、
# pydantic 2.14a、matplotlib 3.11rc。
RUN echo 'cvxpy>=1.5' >> /tmp/ml4t-constraints.txt && \
    uv pip install --python /opt/ml4t/bin/python --no-cache \
    --prerelease=if-necessary-or-explicit \
    --override /tmp/ml4t-constraints.txt /build

# LightGBM 有两条确定性安装路径，各平台内不设回退：
# - amd64：必须从源码构建 CUDA 版本；CUDA 不可用时构建失败；
# - arm64（macOS）：安装 pip wheel；该平台无 NVIDIA GPU，不声明 GPU 支持。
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
        --config-settings=cmake.define.USE_CUDA=ON "lightgbm>=4.6" && \
      /opt/ml4t/bin/python -c "\
import lightgbm as lgb; \
print(f'LightGBM {lgb.__version__}'); \
print('CUDA build: OK (runtime verification requires GPU)')"; \
    fi
# arm64：标准 pip wheel；macOS 上无 NVIDIA GPU
RUN if [ "$TARGETARCH" = "arm64" ]; then \
      /opt/ml4t/bin/pip install --no-cache-dir "lightgbm>=4.6"; \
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

WORKDIR /app
ENV PATH="/opt/ml4t/bin:$PATH"
ENV PYTHONPATH="/app"

# 对 GPU 用户，PyTorch wheel 已捆绑 CUDA 库；nvidia-container-toolkit 会透传
# /dev/nvidia* 并设置以下变量：
# - NVIDIA_VISIBLE_DEVICES
# - LD_LIBRARY_PATH（供 libnvidia-ml.so 等使用）

# Jupyter 配置：禁用 token 认证
ENV JUPYTER_ENABLE_LAB=yes
RUN mkdir -p /etc/jupyter && \
    echo "c.ServerApp.token = ''" >> /etc/jupyter/jupyter_server_config.py && \
    echo "c.ServerApp.password = ''" >> /etc/jupyter/jupyter_server_config.py && \
    echo "c.ServerApp.allow_origin = '*'" >> /etc/jupyter/jupyter_server_config.py && \
    echo "c.ServerApp.disable_check_xsrf = True" >> /etc/jupyter/jupyter_server_config.py

# 注意：Plotly widget 渲染依赖 jupyterlab-plotly 扩展。plotly pip 包会自动安装，
# 不要删除。

# 禁用 catboost-widget 扩展；它会在 JupyterLab 4.x 中触发 "require is not defined"。
# 该 widget 随 catboost 提供，但不兼容现代 JupyterLab。
RUN mkdir -p /etc/jupyter/labconfig && \
    echo '{"disabledExtensions": {"catboost-widget": true}}' > /etc/jupyter/labconfig/page_config.json

# 测试基础设施：预装 pytest 与辅助包，CI 运行时无需再执行 pip install
RUN /opt/ml4t/bin/pip install --no-cache-dir \
    "pytest>=8.0" "pytest-timeout>=2.3"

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
