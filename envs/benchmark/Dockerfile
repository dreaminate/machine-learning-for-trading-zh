# ML4T Benchmark 环境
# 存储性能测试：Parquet、DuckDB、HDF5 与数据库客户端
#
# 用法：
#   docker compose build benchmark
#   docker compose run --rm benchmark python 02_financial_data_universe/18_storage_benchmark_database.py
#
# 注意：本镜像不包含 ArcticDB，因为 PyPI 不提供 Linux ARM64 wheel
# 在 x86 系统上测试 ArcticDB 时，请使用 benchmark-full profile

FROM python:3.14-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# 安装系统依赖。在 linux/arm64 上，questdb Python 客户端没有 PyPI wheel，需要从
# sdist 构建，因此要求较新的 Rust 工具链。Debian 自带 ``cargo`` 版本过旧，故安装
# rustup，使 questdb-rs 在 amd64（有 wheel）和 arm64（从 sdist 构建）上都能编译。
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libhdf5-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# 安装 rustup，为 questdb-rs 构建提供较新的 Rust 工具链
ENV CARGO_HOME=/opt/cargo \
    RUSTUP_HOME=/opt/rustup \
    PATH=/opt/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
        sh -s -- -y --default-toolchain stable --profile minimal

# 安装 uv，用于快速管理包
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# 创建非 root 用户
RUN useradd -m -s /bin/bash ml4t

# 创建虚拟环境
RUN python -m venv /opt/ml4t

# 复制并安装依赖
WORKDIR /build
COPY envs/benchmark/pyproject.toml /build/

# 一次性安装全部依赖，不提供在失败时移除 questdb 的回退路径。成功构建必须包含
# pyproject.toml 声明的每个数据库客户端，避免用户运行时遇到 ``ModuleNotFoundError``。
RUN /opt/ml4t/bin/pip install --no-cache-dir pip setuptools wheel && \
    /opt/ml4t/bin/pip install --no-cache-dir /build && \
    /opt/ml4t/bin/pip install --no-cache-dir "pytest>=8.0" "pytest-timeout>=2.3" "papermill>=2.6" "jupytext>=1.16"

WORKDIR /app
ENV PATH="/opt/ml4t/bin:$PATH"
ENV PYTHONPATH="/app"

# Jupyter 配置
ENV JUPYTER_ENABLE_LAB=yes
RUN mkdir -p /etc/jupyter && \
    echo "c.ServerApp.token = ''" >> /etc/jupyter/jupyter_server_config.py && \
    echo "c.ServerApp.password = ''" >> /etc/jupyter/jupyter_server_config.py && \
    echo "c.ServerApp.allow_origin = '*'" >> /etc/jupyter/jupyter_server_config.py

# 平台检测脚本
RUN echo '#!/bin/bash\n\
ARCH=$(uname -m)\n\
echo "============================================"\n\
echo "ML4T Benchmark Environment"\n\
echo "============================================"\n\
echo "Platform: $(uname -s) $ARCH"\n\
echo ""\n\
if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then\n\
    echo "Running on ARM64 (Apple Silicon compatible)"\n\
    echo "ArcticDB: Not available (use benchmark-full on x86)"\n\
else\n\
    echo "Running on x86_64"\n\
    echo "ArcticDB: Use benchmark-full profile for full benchmarks"\n\
fi\n\
echo ""\n\
echo "Available benchmarks:"\n\
echo "  - Parquet (PyArrow)"\n\
echo "  - DuckDB"\n\
echo "  - HDF5 (PyTables)"\n\
echo "  - ClickHouse"\n\
echo "  - TimescaleDB"\n\
echo "  - QuestDB"\n\
echo "  - InfluxDB"\n\
echo "============================================"' > /usr/local/bin/benchmark-status && chmod +x /usr/local/bin/benchmark-status

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser"]
