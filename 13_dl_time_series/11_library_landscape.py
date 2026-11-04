# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="the-same-forecast-written-six-ways"></a>
#
# # 同一个预测任务的六种写法
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本章此前的每个 notebook 都是直接基于 PyTorch 编写：模型类、训练循环和评估代码。学习一种架构时，这种方式很合适；但要尝试五种架构，就显得低效。本 notebook 使用多个程序库实现同一个单变量预测任务，并比较实际使用*体验*——代码行数、所需依赖，以及接口带来的限制。
#
# **sktime** 最值得理解，因为它不是模型程序库，而是一套接口——`fit`、`predict`、`update`——将任务交给 NeuralForecast、PyTorch Forecasting、HuggingFace 和经典方法处理。因此，将 LSTM 替换为 Chronos 或 ARIMA，只需更换构造器，无需重写流程。**Darts** 采取了另一种方式：使用自有的 `TimeSeries` 容器和自有模型实现。
#
# **表格衡量的是工作量，而非准确度。** 各行使用的目标尺度和测试集不同，因此误差列不能跨行比较；表格所在位置会说明这一点，表格本身也会标出相关列。之所以加入最后值基线，正是为了呈现唯一一组*可以公平比较*的结果。
#
# **学习目标**：
# - 分别使用底层框架和封装接口实现同一预测任务，并核算封装实际节省了什么。
# - 解读比较表，区分哪些列可以跨行比较，哪些不可以。
# - 说明当目标是价格水平而非收益率时，秩相关系数意味着什么。
# - 判断接口限制是否值得用来换取更少的样板代码。
#
# **书中对应内容**：第 13 章第 13.7 节（实践框架）。
#
# **预备条件**：通过标准加载器 `load_etfs()` 获取 ETF 价格数据。

# %%
"""预测程序库概览：比较原生 PyTorch 与 sktime 封装的预测实现。"""

import logging
import tempfile
import time
import warnings
from datetime import datetime

# pytorch_lightning 会在导入时发出此提示，下面的 `from darts...` 会触发该提示，因此必须在导入前设置过滤器，而非与其他过滤器一同设置。
warnings.filterwarnings(
    "ignore",
    message=r".*LeafSpec.*is deprecated",
    module=r".*pytorch_lightning.*",
)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from darts import TimeSeries
from darts.models import RNNModel
from ml4t.diagnostic.metrics import pooled_ic
from sktime.forecasting.chronos import ChronosForecaster
from sktime.forecasting.patch_tst import PatchTSTForecaster

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入时通过 COLORS 启用 ml4t Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% [markdown]
# 下方有三个程序库会向标准错误输出进度提示，例如它们选择的加速器、建议安装日志集成组件，以及通过 sktime 的 Chronos 封装触发的 `transformers` 弃用提示。这些都不代表问题，也不是本 notebook 的输出，因此分别按日志记录器名称屏蔽，而不使用全局过滤器。这些程序库产生的其他警告仍会显示在 notebook 中。

# %%
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("darts").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 60
HORIZON = 5
HIDDEN_SIZE = 64
EPOCHS = 30
BATCH_SIZE = 32
START_DATE = "2015-01-01"


# %%
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

set_global_seeds(SEED)

# %% [markdown]
# <a id="data-spy-close-prices"></a>
#
# ## 数据：SPY 收盘价
#
# 使用单变量序列（SPY 日收盘价），以确保所有程序库看到完全相同的输入。准备两种数据表示：供原生 PyTorch 使用的 NumPy 序列，以及供 sktime/Darts 使用、以工作日为索引的 pandas Series。

# %%
etf_df = load_etfs()
start_dt = datetime.fromisoformat(START_DATE)

spy = (
    etf_df.filter((pl.col("symbol") == "SPY") & (pl.col("timestamp") >= start_dt))
    .sort("timestamp")
    .select(["timestamp", "close"])
)

prices = spy["close"].to_numpy().astype(np.float32)
n_seq = len(prices) - LOOKBACK - HORIZON + 1
split_idx = int(n_seq * 0.8)
train_price_end = split_idx + LOOKBACK + HORIZON
price_mean = prices[:train_price_end].mean()
price_std = prices[:train_price_end].std()
prices_norm = (prices - price_mean) / price_std

print(f"SPY: {len(prices):,} daily observations")

# %% [markdown]
# 上述两个步骤的顺序很重要。先在序列空间中固定训练/测试边界，再仅根据截至 `train_price_end` 的价格计算归一化统计量；该位置是训练序列能够到达的最后一个价格索引，即输入窗口加预测期限。若使用整条序列的均值和标准差进行归一化，测试期间的价格水平就会混入训练输入，构成无法从数据切分本身发现的泄漏。

# %% [markdown]
# <a id="pytorch-sequences-normalized"></a>
#
# ### PyTorch 序列（已归一化）


# %%
def create_sequences(data, lookback, horizon):
    """为单变量预测构造（输入，目标）样本对。"""
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback : i + lookback + horizon].mean())
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


X, y = create_sequences(prices_norm, LOOKBACK, HORIZON)
# split_idx 已在上方按价格序列固定，以确保归一化仅根据训练数据计算
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

X_train_t = torch.FloatTensor(X_train).unsqueeze(-1).to(DEVICE)
y_train_t = torch.FloatTensor(y_train).unsqueeze(-1).to(DEVICE)
X_test_t = torch.FloatTensor(X_test).unsqueeze(-1).to(DEVICE)

print(f"Sequences: train={len(X_train):,}, test={len(X_test):,}")

# %% [markdown]
# <a id="sktime--darts-series-prices-with-datetimeindex"></a>
#
# ### sktime / Darts 序列（含 DatetimeIndex 的价格）

# %%
spy_pd = spy.to_pandas()
spy_series = spy_pd.set_index("timestamp")["close"]
spy_series = spy_series.sort_index()
spy_series.index = pd.DatetimeIndex(spy_series.index)

# 将索引重设为工作日频率，并向前填充缺失日期（如假日等）。
# sktime/NeuralForecast 和 Darts 等程序库要求频率规则一致。
bday_idx = pd.bdate_range(start=spy_series.index.min(), end=spy_series.index.max(), freq="B")
spy_series = spy_series.reindex(bday_idx).ffill().dropna()
spy_series.index.freq = "B"

sk_split = int(len(spy_series) * 0.8)
y_train_sk = spy_series.iloc[:sk_split]
y_test_sk = spy_series.iloc[sk_split : sk_split + HORIZON]
fh_sk = list(range(1, HORIZON + 1))

# %% [markdown]
# <a id="evaluation-helper"></a>
#
# ### 评估辅助函数
#
# **此处的 IC 与本章其他部分的 IC 不同。** Notebook 04–10 计算的是*横截面*秩相关：在每个日期，基金的预测排名是否与实际排名一致？这里仅有一条序列，没有横截面；该辅助函数计算的是预测值与实际值随时间变化的秩相关系数。
#
# 对价格水平序列而言，任何能够追踪价格水平的预测方式——包括重复最后一个观测值（下方基线会展示这一点）——其相关系数都会接近 1。应将 `ic` 列视为模型没有产生荒谬结果的检查指标，其他判断则应看 MSE。


# %%
def evaluate(y_true, y_pred):
    """计算 MSE 和 Spearman IC。"""
    mse = float(np.mean((y_true - y_pred) ** 2))
    ic = pooled_ic(y_pred, y_true) if len(y_true) > 5 else float("nan")
    return {"mse": round(mse, 6), "ic": round(ic, 4) if np.isfinite(ic) else None}


results = []  # 收集各方法结果以供最终比较

# %% [markdown]
# <a id="the-forecast-to-beat"></a>
#
# ### 需要超越的预测基线
#
# 在使用任何程序库之前，先将未来 `HORIZON` 天的平均价格预测为最后观测到的价格。这只需一行代码，是下方所有模型都必须改进的基准；对于价格水平序列，这一基准很难超越，因此更应列入表中。
#
# IC 列也需要同样的提醒。对于具有趋势的价格水平序列，任何追踪该水平的预测都会与结果几乎完全相关，因此接近 1 的秩相关系数反映的是序列本身，而非模型的优劣。基线行会把这一点显示出来。

# %%
preds_naive = X_test[:, -1]
m_naive = evaluate(y_test, preds_naive)
results.append(
    {
        "Model": "Last value",
        "Library": "None",
        "Lines": "~1",
        "Fit + Predict (s)": 0.0,
        **m_naive,
        "Trainable": False,
        "Target Scale": "normalized",
        "Evaluation Points": len(y_test),
    }
)
print(f"Last-value baseline: MSE={m_naive['mse']}, IC={m_naive['ic']}")

# %% [markdown]
# <a id="part-1-raw-pytorch-lstm"></a>
#
# ## 第 1 部分：原生 PyTorch LSTM
#
# 这是“完全掌控”的基线：模型定义、训练循环和评估需要约 50 行样板代码。


# %%
class LSTMForecaster(nn.Module):
    """用于单变量预测的最简 LSTM。"""

    def __init__(self, hidden_size, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


# %%
model = LSTMForecaster(HIDDEN_SIZE).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

start = time.time()
for epoch in range(EPOCHS):
    model.train()
    indices = torch.randperm(len(X_train_t))
    epoch_loss, n_batches = 0.0, 0
    for i in range(0, len(X_train_t), BATCH_SIZE):
        batch_idx = indices[i : i + BATCH_SIZE]
        loss = criterion(model(X_train_t[batch_idx]), y_train_t[batch_idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        n_batches += 1
    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch + 1}/{EPOCHS}: loss={epoch_loss / n_batches:.6f}")
model.eval()
with torch.no_grad():
    preds_pt = model(X_test_t).cpu().numpy().flatten()
pytorch_time = time.time() - start

m = evaluate(y_test, preds_pt)
results.append(
    {
        "Model": "LSTM",
        "Library": "Raw PyTorch",
        "Lines": "~50",
        "Fit + Predict (s)": round(pytorch_time, 1),
        **m,
        "Trainable": True,
        "Target Scale": "normalized",
        "Evaluation Points": len(y_test),
    }
)
print(f"Raw PyTorch LSTM: {pytorch_time:.1f}s, MSE={m['mse']}, IC={m['ic']}")
print(
    f"  against the last-value baseline: MSE={m_naive['mse']}, IC={m_naive['ic']} "
    f"on the same {len(y_test)} points"
)

# %% [markdown]
# 原生 PyTorch LSTM 需要定义模型类、训练循环和评估流程，约 50 行代码。代价是这些样板代码，收益是能够完全控制架构和训练动态。
#
# 将上方打印的两个数值作为本 notebook 唯一一组同尺度、同测试点的比较结果；而且基线完全不需要训练。在把 notebook 中其他数值解读为结果之前，先看这一组。

# %% [markdown]
# <a id="part-2-sktime--neuralforecast-lstm"></a>
#
# ## 第 2 部分：sktime + NeuralForecast LSTM
#
# sktime 封装了 NeuralForecast 的 LSTM：三行代码即可替代约 50 行训练循环。底层循环架构保持相当。
#
# **依赖说明**：sktime 的神经预测器需要 `neuralforecast`，后者依赖 `ray`；适用于 Python 3.14 的 ray wheel 尚未发布
# （[ray-project/ray#56434](https://github.com/ray-project/ray/issues/56434)）。本节描述调用方式，而不实际运行。还需注意，较新版本的 sktime 已将封装器的 `hidden_size` 参数改名为 `encoder_hidden_size`。

# %% [markdown]
# 在依赖满足时，调用形式如下：
# `NeuralForecastLSTM(freq=..., input_size=..., max_steps=..., encoder_hidden_size=...)`
# 随后调用 `fit` 和 `predict`。这样，只需一个构造器就能替代第 1 部分的模型类和整个训练循环。这正是使用封装器的理由；而当前环境也展示了依赖封装器的风险：上方代码在此完全无法运行。

# %% [markdown]
# <a id="part-3-sktime--pytorch-forecasting-n-beats"></a>
#
# ## 第 3 部分：sktime + PyTorch Forecasting N-BEATS
#
# 通过 sktime 的 PyTorch Forecasting 封装器调用 N-BEATS（第 13.2 节）。接口仍是 `fit()`/`predict()`，底层架构则不同。
#
# **依赖说明**：sktime 的 PyTorch Forecasting 封装器需要 `pytorch-forecasting`；上次尝试还遇到了 `max_prediction_length` 与 `max_encoder_length` 相关的封装 API 不匹配。本节仅描述调用方式，并不实际运行。

# %% [markdown]
# 调用形式为 `PytorchForecastingNBeats(max_prediction_length=...,
# max_encoder_length=..., max_epochs=..., trainer_kwargs=...)`，随后与其他预测器一样调用 `fit` 和 `predict`。这正是接口的价值：将 LSTM 替换为 `02_nbeats_interpretable` 中的 N-BEATS，只需更换导入和构造器，不必修改数据流程。
#
# 这也是本 notebook 连续第二个无法执行的封装器；这反映了封装器本身的情况，并非无关插曲。

# %% [markdown]
# <a id="part-4-sktime-patchtst"></a>
#
# ## 第 4 部分：sktime PatchTST
#
# 通过 sktime 的 HuggingFace 集成使用 PatchTST（第 13.5 节）。支持完整训练、微调和零样本模式。
#
# **依赖说明**：PatchTST 使用 sktime 的 HuggingFace 后端，而非 `neuralforecast`，因此可在当前 Python 3.14 环境中运行。首次运行会下载模型产物，并在临时输出目录中进行训练。

# %%
forecaster = PatchTSTForecaster(
    fit_strategy="full",
    config={
        "context_length": LOOKBACK,
        "prediction_length": HORIZON,
        "patch_length": 12,
        "num_hidden_layers": 2,
        "d_model": HIDDEN_SIZE,
    },
    training_args={
        "output_dir": tempfile.mkdtemp(prefix="patchtst_"),
        "num_train_epochs": min(EPOCHS, 10),
        "per_device_train_batch_size": BATCH_SIZE,
        "logging_strategy": "no",
    },
)
start = time.time()
forecaster.fit(y_train_sk, fh=fh_sk)
y_pred = forecaster.predict()
t = time.time() - start

m = evaluate(y_test_sk.values, y_pred.values[:HORIZON])
results.append(
    {
        "Model": "PatchTST",
        "Library": "sktime/HuggingFace",
        "Lines": "~8",
        "Fit + Predict (s)": round(t, 1),
        **m,
        "Trainable": True,
        "Target Scale": "raw_price",
        "Evaluation Points": HORIZON,
    }
)
print(f"sktime PatchTST: {t:.1f}s, MSE={m['mse']}, IC={m['ic']}")

# %% [markdown]
# 通过 HuggingFace 调用 PatchTST 需要更多配置（patch 尺寸、训练参数），但仍遵循 `fit`/`predict` 模式。

# %% [markdown]
# <a id="part-5-sktime-chronos-zero-shot-foundation-model"></a>
#
# ## 第 5 部分：sktime Chronos（零样本基础模型）
#
# Chronos（第 13.6 节）**无需训练**。调用 `fit()` 用于登记历史数据；所有计算都发生在 `predict()` 中。这是快速原型开发的极简流程：无需样板代码，即可得到基线结果。
#
# **依赖说明**：Chronos 也使用 sktime 的 HuggingFace 后端，可在当前 Python 3.14 环境中运行。首次运行会先下载 Chronos 检查点，再生成零样本预测。

# %%
forecaster = ChronosForecaster("amazon/chronos-t5-tiny")
start = time.time()
forecaster.fit(y_train_sk)
y_pred = forecaster.predict(fh=fh_sk)
t = time.time() - start

m = evaluate(y_test_sk.values, y_pred.values)
results.append(
    {
        "Model": "Chronos (tiny)",
        "Library": "sktime/HuggingFace",
        "Lines": "~3",
        "Fit + Predict (s)": round(t, 1),
        **m,
        "Trainable": False,
        "Target Scale": "raw_price",
        "Evaluation Points": HORIZON,
    }
)
print(f"sktime Chronos: {t:.1f}s (zero-shot), MSE={m['mse']}, IC={m['ic']}")

# %% [markdown]
# 零样本推理完全无需训练。准确度取决于任务领域与预训练语料的匹配程度（基础模型详情见第 13.6 节）。

# %% [markdown]
# <a id="part-6-darts-lstm-comparison-point"></a>
#
# ## 第 6 部分：Darts LSTM（比较对象）
#
# Darts 是一种常用替代方案，具有自有的 `TimeSeries` 容器和 API。它提供了 sktime 生态系统之外的一个比较对象。

# %% [markdown]
# Darts 容器有两点值得明确说明。它需要重新索引后的工作日序列，以确保声明的频率一致；其 `TimeSeries` 默认使用 float64，而 Apple Silicon 上 Lightning 训练器的 `accelerator="auto"` 会选择 MPS，MPS 不支持 float64 张量。转换为 float32 后，在 CPU、CUDA 和 MPS 上均可运行。

# %%
spy_bday_df = spy_series.reset_index()
spy_bday_df.columns = ["timestamp", "close"]
ts = TimeSeries.from_dataframe(
    spy_bday_df, time_col="timestamp", value_cols="close", freq="B"
).astype(np.float32)
ts_train = ts[:sk_split]
ts_test = ts[sk_split : sk_split + HORIZON]

# 在此重新确认过滤设置，而不只在导入时设置：导入单元格与此处之间的操作会重新启用 LeafSpec 弃用提示；过滤器必须在警告触发的位置生效，而非只在最初设置时生效。
warnings.filterwarnings(
    "ignore",
    message=r".*LeafSpec.*is deprecated",
    module=r".*pytorch_lightning.*",
)

# 不设置 output_chunk_length：Darts 的 RNNModel 每次预测一步并向前滚动，因此会覆盖传入的任何取值。`predict(HORIZON)` 仍会返回 HORIZON 步的结果。
darts_model = RNNModel(
    model="LSTM",
    input_chunk_length=LOOKBACK,
    training_length=LOOKBACK + HORIZON,
    hidden_dim=HIDDEN_SIZE,
    n_epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    random_state=SEED,
    pl_trainer_kwargs={
        "enable_progress_bar": False,
        "enable_model_summary": False,
        "logger": False,
        "accelerator": "auto",
    },
)
start = time.time()
darts_model.fit(ts_train)
y_pred_darts = darts_model.predict(HORIZON)
t = time.time() - start

m = evaluate(ts_test.values().flatten()[:HORIZON], y_pred_darts.values().flatten()[:HORIZON])
results.append(
    {
        "Model": "LSTM",
        "Library": "Darts",
        "Lines": "~10",
        "Fit + Predict (s)": round(t, 1),
        **m,
        "Trainable": True,
        "Target Scale": "raw_price",
        "Evaluation Points": HORIZON,
    }
)
print(f"Darts LSTM: {t:.1f}s, MSE={m['mse']}, IC={m['ic']}")

# %% [markdown]
# Darts 提供了自包含的生态系统和自有的 `TimeSeries` 容器。`random_state` 参数可以保证可复现，但并非所有封装 API 都提供这一功能。

# %% [markdown]
# <a id="comparison-table"></a>
#
# ## 比较表
#
# 每一行都以相同的 SPY 收盘价数据为起点，表格汇总了实际运行完成的方法。在尝试的六个程序库示例中，当前环境下成功完成的有原生 PyTorch、sktime 的 PatchTST 和 Chronos，以及 Darts；sktime 的 NeuralForecast 封装器因 Python 3.14 上的 `ray` 依赖受阻，PyTorch Forecasting 封装器则因上游 API 不匹配而受阻。最后值基线完全不需要程序库。
#
# **可以跨行比较 `Lines` 和 `Fit + Predict (s)`，不要跨行比较 `mse`。** `Target Scale` 和 `Evaluation Points` 两列说明了原因：原生 PyTorch 和基线拟合的是*归一化*目标，并在数百个滚动窗口上评分；sktime 和 Darts 使用原始价格水平，并基于单个 `HORIZON` 步预测评分。仅尺度差异就会造成数量级变化；即使尺度一致，五个评估点也不足以支持比较。
#
# 唯一*可比较*的一组是基线与原生 PyTorch：二者尺度相同，测试点也相同。这是本 notebook 唯一能够支持的准确度结论；阅读表格其余部分之前，应先看这一组。

# %%
if results:
    comparison = pl.DataFrame(results)
else:
    comparison = None
    print("No results collected -- check library installations.")

comparison

# %% [markdown]
# <a id="boilerplate-lines-of-code-per-approach"></a>
#
# ### 样板代码：各方案所需代码行数
#
# 此表能够清晰衡量实现工作量。原生 PyTorch 方案需要模型类和训练循环；每个封装器则只需构造器以及 `fit` 和 `predict`。代码行数是近似值，但每一行都采用相同计算方式；误差列则无法做到这一点。

# %%
if results:
    _labels = [f"{r['Model']}<br>({r['Library']})" for r in results]
    _lines = [int(str(r["Lines"]).lstrip("~")) for r in results]
    _colors = [
        COLORS["slate"]
        if r["Library"] == "None"
        else COLORS["amber"]
        if "PyTorch" in r["Library"]
        else COLORS["blue"]
        for r in results
    ]
    fig = go.Figure(
        go.Bar(x=_labels, y=_lines, marker_color=_colors, text=_lines, textposition="outside")
    )
    fig.update_layout(
        title="Approximate lines of code per approach",
        yaxis_title="Approximate lines of code",
        showlegend=False,
    )
    show_plotly_with_alt(
        fig,
        "A bar chart of approximate lines of code, one bar per approach, labelled with "
        "the model and the library. The raw PyTorch bar is amber, the library-wrapped "
        "bars navy, and the no-library baseline slate.",
    )

# %% [markdown]
# <a id="when-to-use-each-approach"></a>
#
# ## 各方案的适用场景
#
# 本节正文（第 13.7 节）比较了程序库的*能力*（面板支持、基础模型等）。此表关注的是*实现体验*：
#
# | 方案 | 实现工作量 | 灵活性 | 适用场景 |
# |------|------------|--------|----------|
# | **原生 PyTorch** | 约 50 行，需完整样板代码 | 完全自主控制 | 自定义架构、横截面排序、研究 |
# | **sktime** | 约 3–8 行 | 受限于 `fit`/`predict` API | 快速原型开发、替换后端、标准化基准测试 |
# | **Darts** | 约 10 行 | 中等（使用自有 `TimeSeries` 容器） | 概率预测、自包含生态系统 |
# | **Chronos / TSFM** | 约 3 行，无需训练 | 无（仅零样本模式） | 即时基线、冷启动场景 |
#
# sktime 不是模型程序库，而是一套统一接口——`fit`、`predict`、`update`——将任务交给 NeuralForecast（LSTM、TCN）、PyTorch Forecasting（N-BEATS、TFT）、HuggingFace（PatchTST、Chronos）和经典方法（ETS、ARIMA）处理。因此，可以在不改动数据流程的情况下对 LSTM、基础模型和 ARIMA 进行基准测试。本 notebook 也展示了这种间接调用的代价：这里有两个后端无法安装或调用，而接口无法弥补后端缺失。

# %%
if results:
    _libraries = [r for r in results if r["Library"] != "None"]
    print(f"Library approaches that ran: {len(_libraries)} of 6 attempted")
    trainable = [r for r in _libraries if r["Trainable"]]
    zero_shot = [r for r in _libraries if not r["Trainable"]]
    if trainable:
        fastest = min(trainable, key=lambda r: r["Fit + Predict (s)"])
        print(
            f"Fastest to fit and predict: {fastest['Model']} ({fastest['Library']}) "
            f"at {fastest['Fit + Predict (s)']}s"
        )
    if zero_shot:
        print(f"Zero-shot models: {len(zero_shot)} (no training required)")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **表格中有两列可以跨行比较，误差列则不行。** 一列是代码行数，另一列是墙上时钟时间；所有行都将拟合和预测合并计时，因为这是各方案唯一共同的边界。Chronos 完全不需要拟合，因此若将拟合和预测时间分开，它对应的单元格就会为空，整列也难以解读。误差不能跨行比较：原生 PyTorch 行的目标经过归一化，并在较长的滚动测试集上评分；sktime 和 Darts 行使用原始价格水平，并基于单个 `HORIZON` 步预测评分。尺度差异会让数值相差数个数量级，样本数量差异也会改变方差。表中的 `Target Scale` 和 `Evaluation Points` 用于明确标出这种不匹配。
# 2. **应先看最后值基线这一行。** 它与原生 PyTorch 行使用相同尺度和测试点，因此这两者确实可比；而基线完全不需要训练。对于价格水平序列，这是一项很难超越的基准。
# 3. **价格水平上的秩相关性不能衡量预测能力。** 任何追踪价格水平的预测都会得到接近 1 的得分，包括基线。因此，此 notebook 的 `ic` 列只是诊断指标；多资产 notebook 会改为计算*横截面* IC，以回答仅凭价格水平无法回答的问题。
# 4. **sktime 是接口，不是模型程序库。** 统一的 `fit`/`predict` 接口将任务交给 NeuralForecast、PyTorch Forecasting、HuggingFace 和经典方法处理，因此可以在不改动数据流程的情况下对 LSTM、Chronos 和 ARIMA 进行基准测试。Darts 则作出相反取舍：使用自有容器和模型，自成体系而不委托给其他后端。
# 5. **封装器的代价在于它没有暴露的功能。** 自定义损失、非标准训练计划或横截面目标，都会超出 `fit`/`predict` 接口的能力范围；本章其余部分因此采用原生 PyTorch 编写。
# 6. **能否安装也是比较的一部分。** 并非所有封装器都能运行：打印的计数说明本环境中有多少个尝试的示例成功完成，上方各节则说明了每个失败案例的阻碍。
#
# **下一步**：`12_case_study_insights` 将不再进行单序列演示，而是在 walk-forward 验证下汇总这些架构在本书各案例研究中的表现。
