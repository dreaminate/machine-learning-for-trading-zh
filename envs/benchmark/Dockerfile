# ML4T 基准测试环境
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
COPY pyproject.toml uv.lock /build/root/

# 从 uv.lock 派生完全固定版本的约束，使本镜像复现读者通过 `uv sync` 获得的锁定环境；
# 唯一事实来源是 uv.lock，与 envs/ml4t/Dockerfile 的做法相同。
# 没有此约束，下方会在构建时自由解析到最新兼容版本，偏离锁文件。
# 例如锁文件固定 pandas 2.3.3，却曾安装了 3.0.2；pandas 3 在 PyTables 中存储 `symbol` 列时，
# 每行约多 8 字节，使同一面板在第 2 章 HDF5 基准测试中从 71 MB 增至 79 MB，
# 导致读者使用 Notebook 指定的镜像也无法复现第 2.4 节的数字。
# 只固定锁文件中已有的包；本镜像自身的附加依赖，如数据库客户端和 pykx，不在锁文件中，可自由解析。
# 排除 kaleido：本镜像有意将其限制为 <1.0，而锁文件固定 1.3.0。
# 1.x 需要本镜像未包含的 Chrome 运行时，Notebook 的 fig.write_image 调用也正因此放在 try/except 中。
# 它只影响静态图像导出，绝不影响基准测试数值，因此以镜像的上限为准，不让约束与之冲突。
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN cd /build/root && uv export --frozen --no-emit-project --no-hashes --format requirements-txt \
      | grep -iE '^[a-z0-9._-]+==' \
      | grep -viE '^kaleido==' \
      > /tmp/locked-constraints.txt

# 一次性安装全部依赖，不提供在失败时移除 questdb 的回退路径。成功构建必须包含
# pyproject.toml 声明的每个数据库客户端，避免用户运行时遇到 ``ModuleNotFoundError``。
RUN /opt/ml4t/bin/pip install --no-cache-dir pip setuptools wheel && \
    /opt/ml4t/bin/pip install --no-cache-dir -c /tmp/locked-constraints.txt /build && \
    /opt/ml4t/bin/pip install --no-cache-dir -c /tmp/locked-constraints.txt \
        "pytest>=8.0" "pytest-timeout>=2.3" "papermill>=2.6" "jupytext>=1.16"

WORKDIR /app
ENV PATH="/opt/ml4t/bin:$PATH"
ENV PYTHONPATH="/app"

# Jupyter 配置
ENV JUPYTER_ENABLE_LAB=yes
# 与 envs/ml4t/Dockerfile 一样不使用令牌；安全性仅来自 Compose 将发布端口绑定到 127.0.0.1。
# Origin/XSRF 检查仍保持启用，参见该文件。
RUN mkdir -p /etc/jupyter && \
    echo "c.ServerApp.token = ''" >> /etc/jupyter/jupyter_server_config.py && \
    echo "c.ServerApp.password = ''" >> /etc/jupyter/jupyter_server_config.py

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
