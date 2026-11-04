# ML4T Python 3.12 环境，仅支持 x86
# 用于不支持 Python 3.14 的包：gensim、signatory、esig、pycausalimpact
# 也覆盖遇到 Python 3.14 torch CUDA 导入缺陷的 Notebook
#
# 覆盖范围：
#   Ch05 NB01 (timegan)              — Python 3.14 上的 torch CUDA 问题
#   Ch05 NB03 (sigcwgan_signatures)  — signatory, esig
#   Ch05 NB07 (dp_gan)               — Python 3.14 上的 torch CUDA 问题
#   Ch09 NB06 (path_signatures)      — signatory
#   Ch09 NB12 (wasserstein_regimes)  — esig
#   Ch10 NB01 (word2vec_training)    — gensim
#   Ch10 NB02 (asset_embeddings)     — gensim
#   Ch10 NB03 (sentiment_evolution)  — gensim
#   Ch12 NB10 (shap_nlp_sentiment)   — torch CUDA + shap
#   Ch14 NB06 (conditional_autoencoder) — torch CUDA + shap
#   Ch15 NB06 (fed_announcement_bsts) - tfcausalimpact 位于隔离的 /opt/bsts
#
# 第 21 章 deep_hedging_pfhedge 不在这里：pfhedge 是主依赖，0.22.0 在 Python 3.14、
# numpy 2.3.5 下可以导入并定价，因此该 Notebook 在默认镜像中运行，并声明 `ml4t-gpu`。
#
# 用法：
#   docker compose --profile py312 run --rm py312 python 10_text_feature_engineering/01_word2vec_training.py

FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    libhdf5-dev \
    pkg-config \
    wget \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN useradd -m -s /bin/bash ml4t
RUN python -m venv /opt/ml4t
RUN /opt/ml4t/bin/pip install --no-cache-dir pip setuptools wheel

WORKDIR /build
COPY envs/py312/pyproject.toml /build/
COPY pyproject.toml uv.lock /build/root/

# 从 uv.lock 派生完全固定版本的约束，使本镜像复现读者通过 `uv sync` 获得的锁定环境，
# 与 envs/ml4t 和 envs/benchmark 相同。没有约束时，本镜像曾自由解析并偏离锁文件：
# 锁文件固定 numpy 2.3.5，发布镜像却带有 2.4.6；pyarrow 由 23.0.1 变为 25.0.0，
# polars 由 1.41.1 变为 1.42.1，plotly 由 6.7.0 变为 6.9.0，
# ml4t-diagnostic 反而比锁文件中的版本更旧。使用容器与使用 `uv sync` 的读者运行了不同版本的库。
#
# 有一个包不跟随锁文件：kaleido 在此限制为 <1.0，因为 1.x 需要本镜像未包含的 Chrome 运行时，
# fig.write_image 也因此放在 try/except 中。此例外及其原因与 envs/benchmark/Dockerfile 相同。
# 只固定锁文件已有的包；本镜像仅适用于 3.12 的附加包
# （gensim、signatory、esig、pyrecombine、roughpy）不在锁文件中，可自由解析。
RUN cd /build/root && uv export --frozen --no-emit-project --no-hashes --format requirements-txt \
      | grep -iE '^[a-z0-9._-]+==' \
      | grep -viE '^kaleido==' \
      > /tmp/locked-constraints.txt && \
    test -s /tmp/locked-constraints.txt
RUN uv pip install --python /opt/ml4t/bin/python --no-cache \
    --constraint /tmp/locked-constraints.txt /build

# 第 05/09 章 Notebook 使用的路径签名软件栈（signatory + esig），仅支持 x86。
# numpy 也必须使用约束，否则此步骤会立即撤销上方的版本固定；
# 发布镜像中的 numpy 正是被这一步升级到了 2.4.6。
RUN /opt/ml4t/bin/pip install --no-cache-dir --no-build-isolation "signatory>=1.2" && \
    /opt/ml4t/bin/pip install --no-cache-dir --no-deps "esig>=1.0" && \
    /opt/ml4t/bin/pip install --no-cache-dir -c /tmp/locked-constraints.txt \
        "numpy>=2,<2.5" "pyrecombine>=1.0" "roughpy>=0.2"

# tfcausalimpact 要求 pandas<=2.2 和 NumPy 1.x，而上方路径签名软件栈要求 NumPy 2.x。
# 在同一读者镜像内使用隔离解释器，保留两组各自有效的依赖。
RUN python -m venv /opt/bsts
COPY envs/py312/bsts-pyproject.toml /build/bsts/pyproject.toml
RUN uv pip install --python /opt/bsts/bin/python --no-cache /build/bsts && \
    /opt/bsts/bin/python -m ipykernel install --prefix=/opt/bsts --name python3 \
        --display-name "Python 3.12 (BSTS)" && \
    /opt/bsts/bin/python -c "import importlib.metadata as m; import causalimpact; assert m.version('tfcausalimpact') == '0.0.18'"
COPY envs/py312/kernels/bsts-quiet/kernel.json /opt/bsts/share/jupyter/kernels/bsts-quiet/kernel.json

# 测试基础设施：pytest 与辅助工具，使 CI 无须在运行时执行 pip install
RUN /opt/ml4t/bin/pip install --no-cache-dir -c /tmp/locked-constraints.txt \
    "pytest>=8.0" "pytest-timeout>=2.3"

WORKDIR /app
ENV PATH="/opt/ml4t/bin:$PATH"
ENV PYTHONPATH="/app"

# Polars 通过 jemalloc 分配内存；后者默认保留已释放页的映射，每个工作线程一个 arena，
# muzzy 页不归还。AlgoSeek 转换时，约 100 MB 活跃数据对应的匿名内存保留量曾达到 3.3 GB（#558），
# 每份加载面板的 Notebook 都会受到影响。容器内的上限是 Docker Desktop 的分配额度，而非宿主机 RAM，
# 因此无法再访问的页面会导致运行被终止。立即归还页面会使数据集加载增加 0–4% 开销，
# 紧密解析循环中的开销更高；对受容器内存限制的读者，释放内存更重要。
# Polars 将此设置追加到自身默认值后，jemalloc 对同一键采用最后的设置，因此这是受支持的覆盖方式。
# 在镜像中而非 Python 中设置，因为只有先于 `import polars` 赋值才有效；
# 这样无须每份 Notebook 和脚本自行记得处理，就能全部覆盖。可用 `docker run -e` 覆盖。
ENV _RJEM_MALLOC_CONF=dirty_decay_ms:0,muzzy_decay_ms:0
ENV JUPYTER_ENABLE_LAB=yes

# 与 envs/ml4t/Dockerfile 一样不使用令牌；安全性仅来自 Compose 将发布端口绑定到 127.0.0.1。
# Origin/XSRF 检查保持启用，参见该文件。
RUN mkdir -p /etc/jupyter && \
    echo "c.ServerApp.token = ''" >> /etc/jupyter/jupyter_server_config.py && \
    echo "c.ServerApp.password = ''" >> /etc/jupyter/jupyter_server_config.py

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser"]
