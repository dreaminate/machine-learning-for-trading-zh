# ML4T RAPIDS GBM 基准测试环境
#
# 用途：第 12 章 02_gbm_comparison，比较梯度提升库的 GPU 性能。
# 包含 RAPIDS cuML（XGBoost GPU）、LightGBM CUDA、CatBoost GPU 与 CPU 基准。
#
# 这是面向单个 notebook 的专用镜像，不是通用 ml4t 镜像。
# 仅支持 x86/amd64，因为 RAPIDS 不支持 ARM64。
#
# 用法：
#   docker compose --profile rapids run --rm rapids python 12_gradient_boosting/02_gbm_comparison.py
#
# 要求：NVIDIA GPU 与 nvidia-container-toolkit

# RAPIDS 基础镜像已包含 cuML、cuDF 与 CUDA 运行时
# 固定 RAPIDS 版本以保证可复现性
FROM nvcr.io/nvidia/rapidsai/base:25.04-cuda12.8-py3.12

ENV DEBIAN_FRONTEND=noninteractive

# RAPIDS 基础镜像可能以非 root 用户运行；安装前切换到 root
USER root

# 构建 LightGBM CUDA 所需的系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    libnccl-dev \
    libnccl2 \
    && rm -rf /var/lib/apt/lists/*

# 所有安装都使用 RAPIDS conda 环境中的 pip；附加包直接安装到该环境

# 从 uv.lock 派生完全固定版本的约束，使本镜像复现读者通过 `uv sync` 获得的锁定环境，
# 与 envs/ml4t 和 envs/benchmark 相同。此前镜像只依据开放的版本下限自由解析 ml4t-*，
# 产生严重漂移：上次本地构建带有 ml4t-data 0.1.0b7、ml4t-diagnostic 0.1.0b2
# 和 ml4t-engineer 0.1.0b1，都远落后于锁文件。CI 不构建此镜像，因此未察觉这一漂移。
#
# RAPIDS 是编译后的环境，因此核心科学计算包必须保留基础镜像提供的版本。
# 例如 cuDF 25.4 要求 pandas<2.2.4 和 pyarrow<20，CuPy 要求 numpy<2.3，
# cudf-polars 要求 polars<1.26。该软件栈之外的包以根锁文件为准。
# 稳定版 ml4t-diagnostic 要求 scipy>=1.17，而基础镜像提供 scipy 1.15.2。
# SciPy 是所跟踪包中唯一改用根锁文件版本的包，其余跟踪的包保留基础版本。两组都要验证。
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock /build/root/
COPY envs/rapids/base_constraints.py /build/base_constraints.py
RUN python /build/base_constraints.py > /tmp/rapids-base-versions.txt && \
    grep -viE '^scipy==' /tmp/rapids-base-versions.txt > /tmp/rapids-base-constraints.txt && \
    test -s /tmp/rapids-base-constraints.txt && \
    cd /build/root && uv export --frozen --no-emit-project --no-hashes --format requirements-txt \
      | grep -iE '^[a-z0-9._-]+==' \
      > /tmp/root-constraints.txt && \
    grep -iE '^scipy==' /tmp/root-constraints.txt | head -1 | cut -d';' -f1 \
      | sed 's/[[:space:]]//g' \
      > /tmp/scipy-pin.txt && \
    test -s /tmp/scipy-pin.txt && \
    python -c 'from pathlib import Path; import re; norm=lambda value: re.sub(r"[-_.]+", "-", value.lower()); base={norm(line.split("==", 1)[0]) for line in Path("/tmp/rapids-base-constraints.txt").read_text().splitlines()}; root=Path("/tmp/root-constraints.txt").read_text().splitlines(); Path("/tmp/locked-constraints.txt").write_text("\n".join(line for line in root if norm(line.split("==", 1)[0]) not in base) + "\n")' && \
    test -s /tmp/locked-constraints.txt && \
    grep -iE '^lightgbm==' /tmp/locked-constraints.txt | head -1 | cut -d';' -f1 | tr -d '[:space:]' \
      > /tmp/lightgbm-pin.txt && \
    test -s /tmp/lightgbm-pin.txt && cat /tmp/lightgbm-pin.txt

# 基准测试 Notebook 所需的核心包
RUN pip install --no-cache-dir \
    -c /tmp/rapids-base-constraints.txt \
    -c /tmp/locked-constraints.txt \
    "polars>=1.0" \
    "matplotlib>=3.8" \
    "scikit-learn>=1.5" \
    "catboost>=1.2" \
    "psutil>=5.9" \
    "jupyterlab>=4.1" \
    "ml4t-data>=0.1.2" \
    "ml4t-diagnostic>=0.1.4" \
    "ml4t-engineer>=0.1.3" \
    "pytest>=8.0" \
    "pyyaml>=6.0" && \
    python -c "import cudf, cuml; print('cudf', cudf.__version__, 'cuml', cuml.__version__)" && \
    python /build/base_constraints.py > /tmp/rapids-final-versions.txt && \
    grep -viE '^scipy==' /tmp/rapids-final-versions.txt > /tmp/rapids-final-constraints.txt && \
    grep -iE '^scipy==' /tmp/rapids-final-versions.txt > /tmp/scipy-final.txt && \
    diff -u /tmp/rapids-base-constraints.txt /tmp/rapids-final-constraints.txt && \
    diff -u /tmp/scipy-pin.txt /tmp/scipy-final.txt

# XGBoost：RAPIDS 已包含支持 GPU 的版本，此处验证导入
RUN python -c "import xgboost; print(f'XGBoost {xgboost.__version__}')"

# LightGBM：从源码构建 CUDA 支持，强制要求，不设回退
# 注意：构建时无法访问 GPU，因此不能进行 GPU 验证；detect_gpu_capabilities() 在运行时验证。
#
# 版本来自 uv.lock，绝不使用浮动的 ">=4.6"。自由解析会选取 4.7.0，
# 它在设备链接时使用由 CUDA 13 构建的 libnccl_static.a，而 nvcc 的 nvlink 无法读取。
# 本镜像在 2026-08-10 构建失败，消息为
# "nvlink fatal: Input file libnccl_static.a:common.cu.o ABI version '8' is
# incompatible with target ABI version '7' (target: sm_80)"。
# envs/ml4t/Dockerfile 自 2026-07-27 遇到同样漂移后就从锁文件读取版本；
# 此镜像因 CI 不构建而被遗漏。
RUN pip install --no-cache-dir --force-reinstall --no-deps \
    --no-binary lightgbm \
    --config-settings=cmake.define.USE_CUDA=ON "$(cat /tmp/lightgbm-pin.txt)" && \
    python -c "import lightgbm; print(f'LightGBM {lightgbm.__version__} — CUDA build installed')"

# CatBoost：验证导入；GPU 测试需要在运行时访问 GPU
RUN python -c "from catboost import CatBoostRegressor; print('CatBoost installed')"

WORKDIR /app
ENV PYTHONPATH="/app"

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser", "--allow-root"]
