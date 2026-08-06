# ML4T RAPIDS GBM Benchmark 环境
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

# RAPIDS 基础镜像已包含 cuML、cuDF 与 CUDA runtime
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

# Benchmark notebook 所需的核心包
RUN pip install --no-cache-dir \
    "polars>=1.0" \
    "matplotlib>=3.8" \
    "scikit-learn>=1.5" \
    "catboost>=1.2" \
    "psutil>=5.9" \
    "jupyterlab>=4.1" \
    "ml4t-data>=0.1.0b15" \
    "ml4t-diagnostic>=0.1.0b7" \
    "ml4t-engineer>=0.1.0b2" \
    "pytest>=8.0" \
    "pyyaml>=6.0" \
    --pre

# XGBoost：RAPIDS 已包含支持 GPU 的版本，此处验证 import
RUN python -c "import xgboost; print(f'XGBoost {xgboost.__version__}')"

# LightGBM：必须从源码构建 CUDA 版本，不提供回退路径
# 注意：构建阶段无法访问 GPU，因此不能执行 GPU 验证；运行时由
# detect_gpu_capabilities() 完成检查。
RUN pip install --no-cache-dir --force-reinstall --no-deps \
    --no-binary lightgbm \
    --config-settings=cmake.define.USE_CUDA=ON "lightgbm>=4.6" && \
    python -c "import lightgbm; print(f'LightGBM {lightgbm.__version__} — CUDA build installed')"

# CatBoost：验证 import；GPU 测试需要在运行时访问 GPU
RUN python -c "from catboost import CatBoostRegressor; print('CatBoost installed')"

WORKDIR /app
ENV PYTHONPATH="/app"

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser", "--allow-root"]
