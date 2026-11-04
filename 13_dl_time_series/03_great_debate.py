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
# <a id="linear-baselines-against-a-transformer"></a>
#
# # 线性基线与 Transformer 的比较
#
# **Docker 镜像**：`ml4t-gpu`
#
# 2022 年，Zeng 等人发表了一篇标题以问句形式提出的论文——*Are Transformers Effective for Time Series Forecasting?*，其答案大体是否定的。在九个标准预测基准上，只包含一次矩阵乘法的模型表现与一系列当时被报道为最先进的 Transformer 架构相当或更好。这一结果并未证明注意力机制无法处理序列，而是表明声称它有效的论文并没有拿它与足够有挑战性的模型比较。
#
# 本 notebook 在 SPY 日收益率上复现了该比较的形式。它构建论文中的三个线性模型、一个 Transformer 编码器，以及两个完全不含参数的预测基准，并统一评分。随后运行论文用于论证 Transformer 实际上并未利用时间顺序的诊断：打乱每个输入窗口中的日期，观察模型表现是否变差。
#
# **学习目标**：
# - 构建三种 LTSF-Linear 模型：从窗口到预测的普通线性映射、先将窗口分解为平滑部分和剩余部分的模型，以及映射前先减去最后一个观测值、映射后再加回去的模型。
# - 在相同窗口上构建 Transformer 编码器，并与单个矩阵相比，了解它需要多少参数。
# - 将预测值恒为零和重复最后一个值的预测纳入同一张表，并以它们为基准评估每个训练模型，而非只在模型之间相互比较。
# - 破坏每个输入窗口中的时间顺序，并测量各模型因此损失的表现，据此区分利用序列结构的模型和未利用序列结构的模型。
#
# **书中对应内容**：第 13 章第 13.4 节（线性基线与 Transformer）。Zeng 等（2022），*Are Transformers Effective for Time Series Forecasting?*
#
# **预备条件**：`01_core_architectures`；通过标准加载器 `load_etfs()` 获取 ETF 价格数据。

# %%
"""检验简单线性模型能否在时间序列任务上胜过 Transformer。"""

import os
import time
from datetime import datetime

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from plotly.subplots import make_subplots

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 96
HORIZON = 24
D_MODEL = 32
N_HEADS = 4
N_LAYERS = 2
EPOCHS = 30
BATCH_SIZE = 32
START_DATE = "2015-01-01"


# %%
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

set_global_seeds(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# %% [markdown]
# <a id="the-data"></a>
#
# ## 数据
#
# 比较只使用一条序列：SPY 的日收益率。这是有意的。这里检验的是单序列预测；若加入多只基金构成的面板，模型之间还会出现第二个差异——如何处理横截面——这并非本实验要衡量的内容。
#
# 不过仍会加载五只基金，但仅用于固定交易日历。保留五只基金都交易的日期，就能得到一套无需解释缺口的统一交易日历，与本章其他 notebook 使用的日历相同。之后再从中取出 SPY 列。
#
# 与 `02_nbeats_interpretable` 不同，这里使用收益率而非价格。收益率序列没有趋势需要外推，因此不会出现该 notebook 测量的问题——所有测试输入都位于训练范围之外。这里面对的是另一个更难的问题：几乎没有任何内容可供预测，这正是下方无参数预测难以超越的原因。

# %%
etf_df = load_etfs()

start_dt = datetime.fromisoformat(START_DATE)
SYMBOLS = ["SPY", "QQQ", "IWM", "TLT", "GLD"]

close_wide = (
    etf_df.filter(pl.col("symbol").is_in(SYMBOLS) & (pl.col("timestamp") >= start_dt))
    .pivot(on="symbol", values="close", index="timestamp")
    .drop_nulls()
    .sort("timestamp")
)

feature_cols = [c for c in close_wide.columns if c != "timestamp"]
returns = close_wide.with_columns(
    [pl.col(c).pct_change().alias(c) for c in feature_cols]
).drop_nulls()

series = returns["SPY"].to_numpy().astype(np.float32)
dates = returns["timestamp"].to_numpy()

print(f"{len(series)} trading days shared by all {len(SYMBOLS)} funds, {dates[0]} to {dates[-1]}")
print(
    f"SPY daily return: mean {series.mean():+.5f}, standard deviation "
    f"{series.std():.5f}, so the mean is {abs(series.mean()) / series.std():.3f} "
    f"standard deviations from zero"
)

# %% [markdown]
# <a id="the-series-the-models-have-to-forecast"></a>
#
# ### 模型需要预测的序列
#
# 图中有两个面板。左图是收益率序列本身：没有明显趋势，数值围绕零波动，且波动率呈现成簇爆发。右图是自相关——每一天的收益率与若干天之前收益率之间的相关性——并标出在当前样本规模下无法与零区分的范围，即 $\pm 1.96/\sqrt{n}$。
#
# 将两图放在一起看，notebook 的结果就不再令人意外。打印的均值与零之间只相差标准差的一小部分，因此预测零近似于预测均值。如果几乎所有自相关都落在该范围内，就说明收益率历史的时间顺序与未来值之间几乎没有线性关系，而这正是 notebook 中每个模型都要寻找的内容。

# %%
n_lags = 40
centred = series - series.mean()
denom = float((centred**2).sum())
acf = [float((centred[k:] * centred[:-k]).sum()) / denom for k in range(1, n_lags + 1)]
conf = 1.96 / np.sqrt(len(series))

fig_data = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["SPY daily returns", "Autocorrelation of those returns"],
)
fig_data.add_trace(
    go.Scatter(x=dates, y=series, line=dict(color=COLORS["blue"], width=1), name="Return"),
    row=1,
    col=1,
)
fig_data.add_trace(
    go.Bar(x=list(range(1, n_lags + 1)), y=acf, marker_color=COLORS["slate"], name="ACF"),
    row=1,
    col=2,
)
for sign in (1, -1):
    fig_data.add_hline(y=sign * conf, line_dash="dot", line_color=COLORS["neutral"], row=1, col=2)
fig_data.update_xaxes(title_text="Date", row=1, col=1)
fig_data.update_xaxes(title_text="Lag (trading days)", row=1, col=2)
fig_data.update_yaxes(title_text="Daily return", row=1, col=1)
fig_data.update_yaxes(title_text="Correlation with the return that many days earlier", row=1, col=2)
fig_data.update_layout(
    title="What there is to forecast, before any model is fitted", showlegend=False
)
show_plotly_with_alt(
    fig_data,
    "Two panels. The left plots SPY's daily return against date, centred on zero with "
    "volatility arriving in bursts. The right is a bar chart of the correlation "
    "between a day's return and the return a given number of days earlier, for lags "
    "one to forty, with dotted lines marking the band inside which a correlation is "
    "indistinguishable from zero at this sample size.",
)


# %% [markdown]
# <a id="sequence-builder"></a>
#
# ### 序列构造
#
# 每个输入包含连续 `LOOKBACK` 天的日收益率，目标则是随后的 `HORIZON` 天收益率。与 `01_core_architectures` 中的单日目标不同，这里一次性预测整条路径；下方的线性模型可以通过一次矩阵乘法完成映射，这也使其与 Transformer 的参数量比较具有意义。


# %%
def create_sequences(data, lookback, horizon):
    """通过滑动窗口构造单变量预测的回看窗口与预测期限样本对。"""
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback : i + lookback + horizon])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# %%
X, y = create_sequences(series, LOOKBACK, HORIZON)

n = len(X)
train_target_cutoff = LOOKBACK + int(n * 0.70)
val_target_cutoff = LOOKBACK + int(n * 0.85)
target_start = np.arange(LOOKBACK, len(series) - HORIZON + 1)
target_end = target_start + HORIZON - 1

train_mask = target_end < train_target_cutoff
val_mask = (target_start >= train_target_cutoff) & (target_end < val_target_cutoff)
test_mask = target_start >= val_target_cutoff

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

print(f"Sequences: {X.shape}, Target: {y.shape}")
print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

# %% [markdown]
# 切分边界是收益率序列中的位置，每个样本归入其预测目标所在的数据分区。目标覆盖 `HORIZON` 天，因此预测期限跨越边界的样本会被丢弃，而非分配到任一侧：任何目标日期都不会同时出现在两个分区中。第 6 章介绍了获得生产级估计所需的 walk-forward 流程；若只是比较面对同一切分的模型，一次按时间顺序切分便已足够。

# %% [markdown]
# <a id="model-definitions"></a>
#
# ## 模型定义
#
# <a id="linear-plain"></a>
#
# ### 普通线性模型
# 最简单的基线：通过一次矩阵乘法，将回看窗口映射到预测期限。没有分解，也不进行归一化。


# %%
class Linear(nn.Module):
    """将回看窗口直接映射到预测期限的普通线性模型，是最简单的基线。"""

    def __init__(self, lookback, horizon):
        super().__init__()
        self.linear = nn.Linear(lookback, horizon)

    def forward(self, x):
        return self.linear(x)


# %% [markdown]
# <a id="d-linear-split-the-window-before-mapping-it"></a>
#
# ### D-Linear：先分解窗口再进行映射
#
# 窗口首先被分解为平滑部分和剩余部分。平滑部分是移动平均——将每天替换为其周围 `kernel_size` 天的均值——剩余部分则是窗口减去移动平均后的结果。随后分别对两部分执行独立的线性映射，并将预测相加。其思路是，缓慢漂移和围绕它的波动是需要不同方式外推的两种内容，为它们分别配置矩阵就能让模型区别处理。
#
# 为保持窗口长度，移动平均需要在两端扩展窗口；扩展时重复边缘值，而非补零。补零会使均值向零偏移，偏偏最容易影响预测依赖的两个位置——窗口起点，尤其是最后一天。


# %%
class DLinear(nn.Module):
    """分解线性模型：分别对趋势和平滑后剩余部分进行线性映射。"""

    def __init__(self, lookback, horizon, kernel_size=25):
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.kernel_size = kernel_size
        # 填充在 `forward` 中以 replicate 模式执行。
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
        self.linear_trend = nn.Linear(lookback, horizon)
        self.linear_remainder = nn.Linear(lookback, horizon)

    def forward(self, x):
        # x: (batch, lookback)
        pad = self.kernel_size // 2
        # 通过重复边缘值，使边界处的移动平均使用真实数据，
        # 而非零填充产生的虚拟样本。
        x_padded = nn.functional.pad(x.unsqueeze(1), (pad, pad), mode="replicate")
        trend = self.avg_pool(x_padded).squeeze(1)[:, : self.lookback]
        remainder = x - trend
        return self.linear_trend(trend) + self.linear_remainder(remainder)


# %% [markdown]
# ### N-Linear
# 通过减去最后一个数值对输入进行归一化，经过线性层后再加回该数值。


# %%
class NLinear(nn.Module):
    """归一化线性模型：在线性映射前根据最后一个值进行归一化。"""

    def __init__(self, lookback, horizon):
        super().__init__()
        self.linear = nn.Linear(lookback, horizon)

    def forward(self, x):
        # x: (batch, lookback)
        last_val = x[:, -1:]  # (batch, 1)
        x_norm = x - last_val
        forecast = self.linear(x_norm)
        return forecast + last_val


# %% [markdown]
# <a id="the-transformer-as-the-critique-found-it"></a>
#
# ### 批评所针对的 Transformer 形式
#
# 窗口中的每天都会投影为一个 `D_MODEL` 维向量，即一个 token；再加上可学习的位置向量，使编码器能够区分第 3 天和第 47 天，否则自注意力机制无法做到这一点：注意力会比较每个 token 与其他所有 token，却不包含先后顺序信息。随后运行编码器层，预测头将所有 `LOOKBACK` 个 token 向量展平为一个长向量，并映射为预测结果。
#
# 这个预测头值得关注，因为大部分参数都集中于此，也是下方参数量相差如此之大的主要原因之一。批评所针对的也正是这种设计：模型为位置间的注意力付出代价后，最终仍然拼接所有位置。`04_transformers` 将构建两种改变 token 定义的架构——一种将连续几天作为一个 patch，另一种将某个特征的整段历史作为一个 token——而不是沿用这种结构。


# %%
class SimpleTransformer(nn.Module):
    """用于时间序列预测的基础 Transformer 编码器。"""

    def __init__(self, lookback, horizon, d_model, n_heads, n_layers, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, lookback, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(lookback * d_model, horizon)

    def forward(self, x):
        # x: (batch, lookback)
        x = x.unsqueeze(-1)  # (batch, lookback, 1)
        x = self.input_proj(x)  # (batch, lookback, d_model)
        x = x + self.pos_encoding
        x = self.encoder(x)
        x = x.flatten(1)  # (batch, lookback * d_model)
        return self.head(x)


# %% [markdown]
# <a id="training"></a>
#
# ## 训练


# %%
def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr=1e-3):
    """使用 MSE 损失和提前停止进行训练；返回（最佳状态模型、最佳验证 MSE）。"""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    X_tr = torch.FloatTensor(X_train).to(DEVICE)
    y_tr = torch.FloatTensor(y_train).to(DEVICE)
    X_v = torch.FloatTensor(X_val).to(DEVICE)
    y_v = torch.FloatTensor(y_val).to(DEVICE)
    best_val = float("inf")
    best_state = None
    patience_counter = 0
    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_tr))
        for i in range(0, len(indices), batch_size):
            idx = indices[i : i + batch_size]
            loss = criterion(model(X_tr[idx]), y_tr[idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_v), y_v).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= 5:
            break
    if best_state:
        model.load_state_dict(best_state)
    return model, best_val


# %% [markdown]
# <a id="run-experiments"></a>
#
# ## 运行实验

# %%
model_factories = {
    "Linear": lambda: Linear(LOOKBACK, HORIZON),
    "D-Linear": lambda: DLinear(LOOKBACK, HORIZON),
    "N-Linear": lambda: NLinear(LOOKBACK, HORIZON),
    "Transformer": lambda: SimpleTransformer(LOOKBACK, HORIZON, D_MODEL, N_HEADS, N_LAYERS),
}
models = {}

zero_pred = np.zeros_like(y_test)
repeat_pred = np.repeat(X_test[:, -1:], HORIZON, axis=1)
results = {
    "Zero": {
        "mse": float(np.mean((zero_pred - y_test) ** 2)),
        "mae": float(np.mean(np.abs(zero_pred - y_test))),
        "time": 0.0,
        "params": 0,
    },
    "Closest Repeat": {
        "mse": float(np.mean((repeat_pred - y_test) ** 2)),
        "mae": float(np.mean(np.abs(repeat_pred - y_test))),
        "time": 0.0,
        "params": 0,
    },
}

for name, factory in model_factories.items():
    set_global_seeds(SEED)
    model = factory().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nTraining {name} ({n_params:,} params)...")

    start_time = time.time()
    model, best_val = train_model(model, X_train, y_train, X_val, y_val, EPOCHS, BATCH_SIZE)
    train_time = time.time() - start_time

    model.eval()
    with torch.no_grad():
        pred = model(torch.FloatTensor(X_test).to(DEVICE)).cpu().numpy()

    mse = np.mean((pred - y_test) ** 2)
    mae = np.mean(np.abs(pred - y_test))

    models[name] = model
    results[name] = {"mse": mse, "mae": mae, "time": train_time, "params": n_params}
    print(f"  MSE={mse:.6f}, MAE={mae:.6f}, Time={train_time:.1f}s")

# %% [markdown]
# <a id="results-comparison"></a>
#
# ## 结果比较

# %%
zero_mse = results["Zero"]["mse"]
for result in results.values():
    result["mse_ratio"] = result["mse"] / zero_mse

summary_df = pl.DataFrame(
    [
        {
            "Forecast": name,
            "Parameters": results[name]["params"],
            "Test MSE": results[name]["mse"],
            "MSE / zero forecast": round(results[name]["mse_ratio"], 3),
            "Train seconds": round(results[name]["time"], 1),
        }
        for name in ["Zero", "Closest Repeat", "Linear", "D-Linear", "N-Linear", "Transformer"]
    ]
)
summary_df

# %% [markdown]
# <a id="how-to-read-the-table"></a>
#
# ### 如何解读此表
#
# 决定性的一列是 **MSE / 零预测**。当预测器没有可提供的信息时，它会对每个预测期限中的每一天都预测为零；对收益率序列而言，这并非一个容易击败的弱基准：收益率均值接近零，因此这一预测的平方误差实质上就是收益率本身的方差。得分高于 1 的模型动用了参数，却比什么也不预测离目标更远。
#
# **最近值重复预测**：将最后观测到的收益率延续到整个预测期限。
# - 这是第二个无参数基准，也是 LTSF 论文采用的基准。在收益率序列上，它理应表现不佳，原因值得说明：昨日收益率来自均值近零的分布，重复该值就等于依据一次含噪观测，为整个预测期限承诺一条非零路径。因此在这里，它比零预测基准更差；这一点本身也有信息量——基准的难度取决于预测对象，从电力需求论文中照搬一个基准，并不会连同其难度也一并带来。
#
# **参数量**列是论证的另一半。无论最终误差如何，各模型达到该误差所付出的代价相差很大；线性模型中只有一两个矩阵负责从窗口映射到预测期限。

# %%
ordered_models = ["Zero", "Closest Repeat", "Linear", "D-Linear", "N-Linear", "Transformer"]
bar_colors = [
    COLORS["positive"],
    COLORS["neutral"],
    COLORS["blue"],
    COLORS["slate"],
    COLORS["amber"],
    COLORS["copper"],
]
fig = go.Figure(
    go.Bar(
        x=ordered_models,
        y=[results[name]["mse_ratio"] for name in ordered_models],
        marker_color=bar_colors,
        text=[f"{results[name]['mse_ratio']:.2f}x" for name in ordered_models],
        textposition="outside",
        hovertemplate="%{x}<br>MSE relative to zero: %{y:.2f}x<extra></extra>",
    )
)

fig.update_layout(
    title="Every trained model, measured against saying nothing",
    xaxis_title="Forecast",
    yaxis_title="Test MSE relative to the zero forecast",
    showlegend=False,
    yaxis_range=[0, max(results[name]["mse_ratio"] for name in ordered_models) * 1.15],
)
fig.add_hline(
    y=1,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text="zero forecast",
    annotation_position="right",
)
show_plotly_with_alt(
    fig,
    "A bar chart of six forecasts, from the two no-parameter rules through the three "
    "linear models to the Transformer, each bar giving its test mean squared error as "
    "a multiple of the zero forecast's, with a dotted line at one.",
)

# %% [markdown]
# <a id="does-any-of-them-use-the-ordering"></a>
#
# ## 它们是否利用了时间顺序？
#
# 如果模型确实读取序列，那么当序列不再保持原样时，它的行为应当有所不同。这项诊断会打乱每个测试输入窗口中日期的顺序，然后再次运行模型。模型权重不变，只有输入内容的排列发生改变。
#
# 由于误差本身无法回答这个问题，因此需要测量两项内容。误差说明打乱顺序后平均表现是否变差；两组预测值之间的距离则说明模型输出是否发生变化。预测值可能变化很大，而均方误差的平均值却保持不变，因此误差几乎不变并不能证明模型忽略了时间顺序。只有模型的*预测值*几乎不变，才能说明这一点。
#
# 正是这项检验使原论文的批评更有针对性。Zeng 等人发现，在其基准数据上打乱顺序几乎不会降低 Transformer 的表现，而线性模型则明显受损；这不利于注意力层的核心论据，即它们能够建模不同位置之间的关系。
#
# 这里会在另一种序列上运行相同诊断，解读结果时必须考虑这种差异。原基准使用电力负荷和汇率数据，其中存在日周期和周周期可供发现。日度股票收益率几乎没有任何模型可以利用的序列结构，因此这里观察到的较小打乱效应，反映的不只是架构，也反映了序列本身。下方会分别展示这两种解读。

# %%
# 在原始及打乱后的测试输入上评估所有模型
X_test_t = torch.FloatTensor(X_test).to(DEVICE)

# 分别打乱每个样本的时间步
rng = np.random.default_rng(SEED)
X_shuffled = X_test.copy()
for i in range(len(X_shuffled)):
    rng.shuffle(X_shuffled[i])
X_shuffled_t = torch.FloatTensor(X_shuffled).to(DEVICE)

shuffle_results = []
for name, model in models.items():
    model.eval()
    with torch.no_grad():
        pred_orig = model(X_test_t).cpu().numpy()
        pred_shuf = model(X_shuffled_t).cpu().numpy()

    mse_orig = float(np.mean((pred_orig - y_test) ** 2))
    mse_shuf = float(np.mean((pred_shuf - y_test) ** 2))
# 两组预测值之间的均方根距离，除以原始预测值的均方根幅度。
    pred_shift = float(
        np.sqrt(np.mean((pred_shuf - pred_orig) ** 2)) / np.sqrt(np.mean(pred_orig**2))
    )
    shuffle_results.append(
        {
            "Model": name,
            "MSE (original)": round(mse_orig, 6),
            "MSE (shuffled)": round(mse_shuf, 6),
            "Delta (%)": round(100 * (mse_shuf - mse_orig) / mse_orig, 1),
            "Prediction shift": round(pred_shift, 3),
        }
    )

shuffle_df = pl.DataFrame(shuffle_results)

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Change in error", "How far the predictions moved"],
)
fig.add_trace(
    go.Bar(
        x=shuffle_df["Model"],
        y=shuffle_df["Delta (%)"],
        marker_color=COLORS["blue"],
        text=[f"{value:+.1f}%" for value in shuffle_df["Delta (%)"]],
        textposition="outside",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=shuffle_df["Model"],
        y=shuffle_df["Prediction shift"],
        marker_color=COLORS["amber"],
        text=[f"{value:.3f}" for value in shuffle_df["Prediction shift"]],
        textposition="outside",
    ),
    row=1,
    col=2,
)
fig.add_hline(y=0, line_color=COLORS["neutral"], row=1, col=1)
fig.add_hline(
    y=1.0,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text="disagreement as large as the forecast",
    annotation_position="bottom right",
    row=1,
    col=2,
)
fig.update_yaxes(title_text="Change in test MSE (%)", row=1, col=1)
fig.update_yaxes(title_text="Prediction shift (0 = unchanged)", row=1, col=2)
fig.update_layout(title="Two different questions about the same shuffle", showlegend=False)
show_plotly_with_alt(
    fig,
    "Two bar charts over the same four trained models. The left gives the percentage "
    "change in test mean squared error when the days inside every input window are "
    "randomly reordered. The right gives how far each model's predictions moved, as the "
    "root-mean-square gap between its original and shuffled predictions divided by the "
    "root-mean-square size of the originals, with zero meaning unchanged.",
)

# %% [markdown]
# 两个面板回答不同的问题，而这种区别正是本节要强调的内容。
#
# **左侧面板只显示平均平方误差变化了多少。** 误差是对每个测试窗口取平均，因此会掩盖窗口内部的情况：两组预测值可能都以相近幅度偏离接近零的目标值，但彼此完全不同。此处柱形接近零表示打乱顺序几乎没有降低模型准确度，并不表示模型给出了相同预测。
#
# **右侧面板检验预测是否发生变化。** 它计算每个模型原始预测与打乱后预测之间的均方根距离，并除以原始预测的均方根幅度。数值为零表示模型对重新排序的窗口仍输出相同数值，因此在这些测试窗口和这一次打乱中没有读取位置信息。数值为 1 表示两组预测之间的均方根差异，与原始预测的幅度相当；高于 1 则表示差异更大。该指标只衡量差异大小，不说明任一预测的方向；若打乱后的预测只是原预测的倍数，也会在此反映出来。
#
# 这里有意使用距离而非相关系数。若预测值是原值的两倍再加一个常数，相关系数仍为 1，但模型输出显然受位置信息影响。相关系数衡量线性关联，而非数值一致性；只有距离能回答“数值是否发生变化”。
#
# 应结合两个面板，并对照原批评的预测来阅读。原批评认为线性模型依赖位置信息，而 Transformer 不依赖，因此预测右侧面板会呈现明显不平衡：线性模型的柱形较高，Transformer 接近零；而左侧面板中，各模型的误差变化可能都很小。若图表确实呈现这种情况，那么其核心理由是建模位置间关系的注意力层，所产生的输出却几乎不依赖位置；任何准确度表格都无法揭示这一点。
#
# **本结果无法确定什么。** 左侧面板没有估计不确定性，因此无论柱形较小还是较大，都尚不能证明这是真实效应。由于窗口相互重叠，估计不确定性不能只靠统计窗口数量：相邻样本共享 `HORIZON - 1` 个目标日，因此误差高度相关，有效独立观测数远低于行数。忽略这一点的检验会给出远窄于证据所支持范围的置信区间。此外，如果模型预测值发生变化而误差没有变化，说明它读取了位置信息却未从中获益；对日度股票收益率而言，这正是预期结果，反映的是序列本身，而非架构。
#
# 无论使用什么数据集，这一普遍经验都成立：若声称某种架构利用了某种结构，就可以破坏输入中的该结构，再次评分以检验这一说法。该检验只需增加一次前向传播，准确度表格本身无法替代它。

# %% [markdown]
# <a id="does-a-longer-input-window-help"></a>
#
# ## 加长输入窗口有帮助吗？
#
# Zeng 等人报告称，给线性模型更长的输入窗口会持续改善其表现，而 Transformer 则保持不变或变差；这是额外位置未被利用的第二个迹象。这里将拟合三种窗口长度。
#
# 所有模型都在**验证窗口**上评分。验证集的用途就是比较候选配置；若读取保留区间来选择窗口长度，就会消耗该区间：之后报告的每个数值，都是基于已使用该区间作出的选择。
#
# 为确保扫描只改变窗口长度，两项内容保持固定。所有候选配置面对相同的目标日期，因为切分边界是在收益率序列上固定的，而非按各自的序列样本数计算比例。此外，每种配置都从最长窗口首次能够覆盖的日期开始构造训练样本，因此三种配置都在相同日期上拟合；否则较短窗口会使用更多训练样本，误差差异就可能来自样本数量不同。

# %%
lookback_values = [48, 96, 192]
sweep_first_target = max(lookback_values)
lookback_results = []

for lb in lookback_values:
    X_lb, y_lb = create_sequences(series, lb, HORIZON)
    target_start_lb = np.arange(lb, len(series) - HORIZON + 1)
    target_end_lb = target_start_lb + HORIZON - 1
    train_mask_lb = (target_start_lb >= sweep_first_target) & (target_end_lb < train_target_cutoff)
    val_mask_lb = (target_start_lb >= train_target_cutoff) & (target_end_lb < val_target_cutoff)

    X_train_lb, y_train_lb = X_lb[train_mask_lb], y_lb[train_mask_lb]
    X_val_lb, y_val_lb = X_lb[val_mask_lb], y_lb[val_mask_lb]
    zero_val_mse = float(np.mean(y_val_lb**2))

    lb_factories = {
        "Linear": lambda lb=lb: Linear(lb, HORIZON),
        "D-Linear": lambda lb=lb: DLinear(lb, HORIZON),
        "Transformer": lambda lb=lb: SimpleTransformer(lb, HORIZON, D_MODEL, N_HEADS, N_LAYERS),
    }

    for name, factory in lb_factories.items():
        set_global_seeds(SEED)
        model = factory().to(DEVICE)
        model, _ = train_model(
            model,
            X_train_lb,
            y_train_lb,
            X_val_lb,
            y_val_lb,
            EPOCHS,
            BATCH_SIZE,
        )
        model.eval()
        with torch.no_grad():
            pred_lb = model(torch.FloatTensor(X_val_lb).to(DEVICE)).cpu().numpy()
        mse_lb = float(np.mean((pred_lb - y_val_lb) ** 2))
        lookback_results.append(
            {
                "Lookback": lb,
                "Model": name,
                "MSE ratio": mse_lb / zero_val_mse,
            }
        )
    print(f"  {lb}-day window, {int(train_mask_lb.sum())} training examples: done")

lookback_df = pl.DataFrame(lookback_results)

fig = go.Figure()
for name, color, dash in [
    ("Linear", COLORS["blue"], "solid"),
    ("D-Linear", COLORS["amber"], "dash"),
    ("Transformer", COLORS["copper"], "solid"),
]:
    subset = lookback_df.filter(pl.col("Model") == name)
    show_text = name == "Transformer"
    fig.add_trace(
        go.Scatter(
            x=subset["Lookback"],
            y=subset["MSE ratio"],
            mode="lines+markers+text" if show_text else "lines+markers",
            name=name,
            line=dict(color=color, dash=dash),
            text=[f"{value:.2f}x" for value in subset["MSE ratio"]] if show_text else None,
            textposition="top center",
            hovertemplate=f"{name}<br>Lookback: %{{x}}<br>Relative MSE: %{{y:.2f}}x<extra></extra>",
        )
    )
fig.add_hline(
    y=1,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text="zero forecast",
    annotation_position="right",
)
fig.update_layout(
    title="Validation error against the length of the input window",
    xaxis_title="Input window (trading days)",
    yaxis_title="Validation MSE relative to the zero forecast",
    xaxis=dict(tickmode="array", tickvals=lookback_values),
)
show_plotly_with_alt(
    fig,
    "Three lines, one each for the plain linear model, the decomposition linear "
    "model and the Transformer, plotting validation mean squared error as a multiple "
    "of the zero forecast's against input window length at three settings, with a "
    "dotted line at one.",
)

# %% [markdown]
# 每条曲线只有三个点，足以看出曲线是否变化，却不足以描述架构的扩展特性；原研究在信号丰富得多的数据上扫描了更多设置。应如实理解这里的结果：它是在专用于选择配置的数据分区上，检查窗口长度是否依据测量而非习惯选定。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **若表中没有无参数基准，两种架构之间的比较就没有意义。** 两个模型可以互相排出高下，但它们可能都不如预测零；在第三行加入之前，这种排名看起来像一项发现。这正是本 notebook 所复现的批评要点：Transformer 论文彼此之间进行了比较。
# 2. **借用基准的定义，不要照搬它的难度。** 在价格水平上，重复最后一个观测值是很有挑战性的基准；在收益率序列上则很弱，因为收益率来自均值近零的分布，重复它就等于依据一个含噪数值承诺一条预测路径。取自其他数据论文的基准，必须根据当前任务重新论证。
# 3. **通过破坏某种结构来检验架构是否利用了它。** 若声称某架构利用了时间顺序，就打乱每个输入中的顺序并再次运行。只需增加一次前向传播，准确度表格无法代替这一检验。
# 4. **在预测值上评估该检验，而不只看误差。** 平均平方误差可能不变，底层预测值却已完全改变，因此误差柱形平坦本身无法回答问题。测量原始预测与打乱后预测之间的距离，才能直接回答；这里必须使用距离，因为任何仿射变换都能得到 1 的相关系数，相关系数无法判断数值是否变化。
# 5. **在验证分区上选择设置，并明确说明。** 此处的窗口扫描属于模型选择；若把它当作最终结果报告，就会把保留区间用于已经作出的选择。
#
# **已知局限。** 此处只有一条序列、一次按时间顺序的切分、一个随机种子和一个预测期限；除窗口扫描外也没有超参数搜索。因此，这里不能对这些架构进行普遍排名；日度股票收益率上的具体结果主要由几乎无可预测内容这一事实决定。这里的 Transformer 是原批评所针对的基础编码器，其预测头会展平所有位置，并非后来回应该批评的架构；`04_transformers` 将构建其中两种。表中的训练时间是在共享机器上测得的墙上时钟时间，仅供参考。
#
# **下一步**：`04_transformers` 将构建 PatchTST 和 iTransformer；两者都改变了 token 的定义，让注意力机制能够利用位置信息。
