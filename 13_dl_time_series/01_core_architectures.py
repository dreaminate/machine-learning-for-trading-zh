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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="core-deep-learning-architectures-for-time-series"></a>
#
# # 时间序列的核心深度学习架构
#
# **Docker 镜像**：`ml4t-gpu`
#
# 四种神经网络读取相同的输入——某只交易所交易基金最近 60 天的日收益率——并分别预测该基金下一天的收益率。它们的区别只在于如何处理这个窗口。全连接网络将其展平为一个长向量；一维卷积则用一个小滤波器沿窗口滑动。LSTM 和 GRU 每次处理一天，并逐步传递累积的状态摘要。本 notebook 衡量的正是后一种做法：逐步扫描窗口所需的计算量会随窗口长度增加，而这种计算代价是否能换来准确度，是本章其余内容要探讨的问题。
#
# **学习目标**：
# - 在 PyTorch 中用同一输入构建全连接网络、一维卷积网络、LSTM 和 GRU，使它们之间唯一的差异是架构。
# - 对照训练损失曲线与同一网络在未参与训练的日期上的误差，避免把训练曲线下降误当作预测改善。
# - 以毫秒为单位测量每种网络的单步训练时间，并与其达到的误差一并比较。
# - 随着输入窗口变长，观察计算代价如何变化，并理解逐步扫描窗口的网络为何与一次性读取整个窗口的网络具有不同的扩展方式。
#
# **书中对应内容**：第 13 章第 13.1 节“循环网络及其局限”。LSTM 的原始形式见 Hochreiter 和 Schmidhuber（1997）。
#
# **预备条件**：ETF 价格数据（通过标准加载器 `load_etfs()` 获取）。

# %%
"""时间序列的核心深度学习架构：比较 MLP、CNN、LSTM 和 GRU 的收益率预测表现。"""

import os

# 在首次调用 CUDA/cuBLAS 之前设置此项，以启用确定性 GEMM 内核
# （见下文的可复现性说明）；在 CPU 上不会产生影响。
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from ml4t.diagnostic.metrics import cross_sectional_ic_series

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% tags=["parameters"]
SEED = 42
LOOKBACK = 60
HORIZON = 1
HIDDEN_SIZE = 64
EPOCHS = 50
BATCH_SIZE = 32
SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "USO"]
START_DATE = "2015-01-01"
LOOKBACKS = [30, 60, 120, 240]
VALIDATION_START = 0.65
TEST_START = 0.80

# %% [markdown]
# <a id="getting-the-same-numbers-twice"></a>
#
# ## 重复运行得到相同数值
#
# 固定随机种子仍不足以让 GPU 训练完全可复现。随机种子固定了随机选择——例如网络的初始权重、窗口的打乱顺序——但 GPU 会把一批浮点数的求和拆分到数千个核心上，再合并各部分结果；同一代码的两次运行中，这些部分结果的到达顺序可能不同。浮点加法不满足结合律，因此顺序不同会造成极细微的和差异；经过 50 个 epoch 的累积后，模型差异可能变得肉眼可见。
#
# `torch.use_deterministic_algorithms(True)` 会要求 PyTorch 拒绝使用没有固定运算顺序实现的操作，并在存在固定顺序实现时始终使用该版本。Notebook 顶部、首次调用 CUDA 之前设置的 `CUBLAS_WORKSPACE_CONFIG`，使矩阵乘法可以使用这些确定性实现。`seed_all` 会再次确认这两项设置并重置随机种子；每次构建网络前都会调用它，使四种网络都从同一随机序列开始，不受此前运行内容影响。
#
# 这些设置能保证在同一台机器、同一 PyTorch 构建版本上重复运行。换用另一块 GPU 会得到略有差异的数值；运行时间则完全不保证可复现，因为它取决于机器上同时运行的其他任务。


# %%
def seed_all(seed: int = SEED) -> None:
    """为 Python/NumPy/Torch 设定随机种子，并再次确认按固定顺序执行。"""
    set_global_seeds(seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# %%
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

seed_all(SEED)

# %% [markdown]
# <a id="the-data"></a>
#
# ## 数据
#
# 输入数据是八只交易所交易基金的每日收盘价，每只基金追踪一篮子资产，而非单家公司。它们覆盖不同的风险来源——美国大盘股、美国小盘股、美国以外的发达市场和新兴市场、长期美国国债、黄金和原油——因此下文报告的结果不只反映某一个市场。价格会转换为日**收益率**，即相对于前一日收盘价的变动比例。这是因为即使基金价格水平相差很大，收益率的数量级仍大致可比；若直接使用原始价格训练，网络主要学到的会是各基金自身的价格水平。
#
# 整个样本期都使用这八只基金。它们在整个期间均已存在且持续交易，因此没有基金中途进入或退出样本，分析也不依赖于事后知道哪些基金存续下来。

# %%
EXPOSURE = {
    "SPY": "US large-cap equity",
    "QQQ": "US large-cap growth equity",
    "IWM": "US small-cap equity",
    "EFA": "Developed non-US equity",
    "EEM": "Emerging-market equity",
    "TLT": "Long-dated US Treasuries",
    "GLD": "Gold",
    "USO": "Crude oil",
}

# %%
etf_df = load_etfs()

start_dt = datetime.fromisoformat(START_DATE)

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

# %% [markdown]
# <a id="what-the-eight-funds-look-like"></a>
#
# ### 八只基金的特征
#
# 每只基金占一行，列出其风险敞口以及样本期内日收益率的年化标准差——即日标准差乘以 $\sqrt{252}$，其中 252 是一年中的交易日数。此列数值的跨度正是要展示的重点。原油的日波动可能是长期美国国债的数倍，但同一个网络以相同方式训练后会同时处理二者。所有基金使用相同的日期范围和交易日：上方宽表只保留八只基金都交易的日期，因此每只基金贡献相同的交易日。

# %%
profile = pl.DataFrame(
    {
        "Symbol": SYMBOLS,
        "Exposure": [EXPOSURE[s] for s in SYMBOLS],
        "Annualised volatility (%)": [
            round(float(returns[s].std()) * np.sqrt(252) * 100, 1) for s in SYMBOLS
        ],
    }
)
print(
    f"{returns.height} trading days shared by all {len(SYMBOLS)} funds, "
    f"{returns['timestamp'][0]} to {returns['timestamp'][-1]}"
)
profile

# %% [markdown]
# <a id="turning-the-return-series-into-training-examples"></a>
#
# ## 将收益率序列转换为训练样本
#
# 一个训练样本是一个**窗口**：某只基金此前 `LOOKBACK` 天的日收益率，以及该基金 `HORIZON` 天后的收益率。每次将窗口向前移动一天，就能把每只基金的收益率序列转换成数千个相互重叠的样本；再将八只基金的样本叠加，形成一个合并数据集。这里有意采用合并训练：同一个网络拟合八只基金，而不是每只基金各训练一个网络，因此下方比较不会由某只恰好更容易预测的基金决定。
#
# 目标是下一天的收益率。次日收益率几乎不可预测，这正是设计意图：信号近乎为零的目标能让 notebook 聚焦于不同架构的计算代价，而不是哪种架构胜出。

# %% [markdown]
# <a id="sliding-one-window-along-one-fund"></a>
#
# ### 沿一只基金的序列滑动窗口
#
# `create_sequences` 接收一只基金的收益率序列，并返回窗口堆叠结果及其对应目标。窗口 `i` 覆盖位置 `i` 到 `i + lookback - 1`，其目标位于 `i + lookback + horizon - 1`，因此任何窗口都不包含自己的目标值。


# %%
def create_sequences(data: np.ndarray, lookback: int, horizon: int):
    """构造单变量输入序列及其未来 horizon 期收益率目标。"""
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback + horizon - 1])
    return np.array(X), np.array(y)


# %% [markdown]
# <a id="splitting-on-dates-not-on-window-counts"></a>
#
# ### 按日期划分，而非按窗口数量划分
#
# 三个数据区间按**样本交易日序列中的日历位置**划分，边界分别位于交易日的 `VALIDATION_START` 和 `TEST_START` 比例处。每个样本根据其目标值所在日期进行归类：第一个边界之前的目标用于训练网络；两个边界之间的目标在每个 epoch 后计算得分，但不用于训练；第二个边界之后的目标仅在训练结束时评估一次。Notebook 中没有任何内容——无论是权重、停止位置还是架构选择——会根据第三个区间决定。
#
# 依据目标日期而非窗口数量比例划分，后面比较窗口长度才有意义。长度为 `lookback` 天的窗口要等到具备 `lookback` 天历史后才能开始，因此窗口越长，样本越少；若从各自样本中按固定比例切分，不同窗口长度对应的验证区间会落在不同日期，比较的就会是不同市场时期，而非不同架构。按每个样本的目标日期划分，可以让所有窗口长度共用固定的验证集和测试集日期。
#
# 仍需设置一个时间间隔。样本目标是窗口结束后 `HORIZON` 天某一天的收益率，因此训练数据会在第一个验证目标之前 `HORIZON` 天截止：网络拟合所用的任何日期都不会落在第一个评分日期的预测期限之内。调用者还可以通过 `first_target_pos` 将所有样本集的起始日期设为同一天；后面的窗口长度扫描会使用这一参数，使改变窗口长度只改变每个样本可见的历史长度，而不影响其他因素。


# %%
def create_panel_sequences(
    returns_df: pl.DataFrame,
    symbols: list[str],
    lookback: int,
    horizon: int,
    val_start_fraction: float = VALIDATION_START,
    test_start_fraction: float = TEST_START,
    first_target_pos: int | None = None,
) -> dict[str, np.ndarray]:
    """合并各标的窗口，并按固定日期划分为训练、验证和测试区间。"""
    timestamps = returns_df["timestamp"].to_numpy()
    n_days = len(timestamps)
    val_start = int(n_days * val_start_fraction)
    test_start = int(n_days * test_start_fraction)
    earliest = lookback + horizon - 1
    target_pos = np.arange(earliest, n_days)  # 与 create_sequences 逐元素对齐
    selectors = {
        "train": (target_pos >= max(earliest, first_target_pos or earliest))
        & (target_pos < val_start - horizon),
        "val": (target_pos >= val_start) & (target_pos < test_start - horizon),
        "test": target_pos >= test_start,
    }
    if any(sel.sum() == 0 for sel in selectors.values()):
        raise ValueError(f"lookback {lookback}: a stretch came out empty")

    parts: dict[str, list[np.ndarray]] = {
        f"{axis}_{split}": [] for split in selectors for axis in ("X", "y")
    }
    parts |= {"test_dates": [], "test_symbols": []}
    for symbol in symbols:
        X_symbol, y_symbol = create_sequences(returns_df[symbol].to_numpy(), lookback, horizon)
        for split, sel in selectors.items():
            parts[f"X_{split}"].append(X_symbol[sel])
            parts[f"y_{split}"].append(y_symbol[sel])
        parts["test_dates"].append(timestamps[target_pos[selectors["test"]]])
        parts["test_symbols"].append(np.full(int(selectors["test"].sum()), symbol))
    return {name: np.concatenate(chunks) for name, chunks in parts.items()}


# %% [markdown]
# <a id="scoring-a-forecast-the-information-coefficient"></a>
#
# ### 预测评分：信息系数
#
# 平方误差衡量预测值与实际收益率相差多远，但不能说明预测是否有用，因为交易者依据排序行动：买入预测表现最好的基金，避开预测表现最差的基金。**信息系数**（IC）直接衡量这种排序能力。对每个日期，先按预测值给八只基金排名，再按实际收益率排名，并计算两组排名之间的相关性，即 Spearman 秩相关系数。预测排序完全正确时取值为 `+1`，完全颠倒时为 `-1`，预测不含排序信息时为 `0`。最后，notebook 对测试日期上的日度 IC 取平均。
#
# 有两项设置需要注意。`min_obs=5` 表示至少有八只基金中的五只出现时才计算该日期的评分；若采用程序库默认值 10，则八只基金构成的面板会丢弃所有日期。如果某个日期网络对八只基金都预测出*同一个*数值，预测排名就全部并列，相关性无从计算，程序库会返回 `NaN`。这些日期会从平均值计算中剔除，并单独计入**覆盖率**，这样经常产生并列预测的网络不会被仅在幸存日期上计算的平均值掩盖。剔除时必须显式检查 `NaN`：polars 将 `NaN` 和 null 视为不同值，`drop_nulls` 不会移除 `NaN`，其中只要留下一个，均值也会变成 `NaN`。


# %%
def cross_sectional_ic(y_true, y_pred, dates, symbols):
    """计算有定义日期上的横截面 Spearman IC 均值及日期覆盖情况。

    返回一个字典，其中包含 IC 均值（仅针对有定义的日期计算），以及有定义日期数和总日期数。若模型对所有标的的预测均相同（排名方差为零），该日期的 IC 为 `NaN`；这类日期会从均值计算中剔除（同时过滤 null 和 NaN，因为 polars 的 `drop_nulls` 会保留 NaN）。
    """
    pred_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "prediction": y_pred})
    ret_df = pl.DataFrame({"timestamp": dates, "symbol": symbols, "forward_return": y_true})
    ic_per_date = cross_sectional_ic_series(
        pred_df,
        ret_df,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
        min_obs=5,
    )
    defined = ic_per_date.filter(pl.col("ic").is_not_null() & pl.col("ic").is_not_nan())
    n_total = ic_per_date.height
    n_defined = defined.height
    mean_ic = float(defined["ic"].mean()) if n_defined else float("nan")
    return {"ic": mean_ic, "n_defined": n_defined, "n_total": n_total}


# %% [markdown]
# <a id="building-the-three-stretches"></a>
#
# ### 构造三个数据区间
#
# PyTorch 要求张量形状为 `(examples, time steps, features)`；这里的特征只有收益率一个，因此窗口末尾会增加一个长度为 1 的维度。


# %%
def to_tensor(array: np.ndarray) -> torch.Tensor:
    """将一组窗口或目标数组移到计算设备上。"""
    return torch.FloatTensor(array).unsqueeze(-1).to(DEVICE)


# %%
splits = create_panel_sequences(returns, SYMBOLS, LOOKBACK, HORIZON)
test_dates, test_symbols = splits["test_dates"], splits["test_symbols"]

X_train_t, y_train_t = to_tensor(splits["X_train"]), to_tensor(splits["y_train"])
X_val_t, y_val_t = to_tensor(splits["X_val"]), to_tensor(splits["y_val"])
X_test_t, y_test_t = to_tensor(splits["X_test"]), to_tensor(splits["y_test"])

print(
    f"Windows of {LOOKBACK} days pooled over {len(SYMBOLS)} funds: "
    f"{len(splits['X_train']):,} for training, {len(splits['X_val']):,} for watching, "
    f"{len(splits['X_test']):,} held to the end"
)
print(
    f"Held-back targets run {splits['test_dates'].min()} to {splits['test_dates'].max()}; "
    f"training stops {HORIZON} trading day(s) short of each boundary"
)

# %% [markdown]
# <a id="the-four-networks"></a>
#
# ## 四种网络
#
# 四种网络都接收同一个窗口并输出一个数值。它们的区别在于如何处理窗口，每种选择都隐含着对收益率序列中有效结构所在位置的不同假设。
#
# 它们**没有**按规模配平。每种网络都按其架构在 `HIDDEN_SIZE` 单元下的常见形式编写，因此参数数量相差数倍；结果中会打印参数量，便于结合规模解读计算代价。若要将参数数量调成相同，就必须把循环网络缩小到实际无人使用的规模，这回答的并不是本章提出的问题。

# %% [markdown]
# <a id="the-fully-connected-network"></a>
#
# ### 全连接网络
#
# 窗口被展平为一个含 `lookback` 个数值的向量，再依次通过三个全连接层。展平操作丢失了数值在时间上的顺序：位置 3 和位置 47 只是两个输入槽位，网络必须从数据中学习二者之间的关系。作为交换，所有输入可同时处理，因此整个前向传播只需执行几次矩阵乘法，各步骤之间无需等待。


# %%
class MLPForecaster(nn.Module):
    def __init__(self, lookback: int, hidden_size: int):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(lookback, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


# %% [markdown]
# <a id="the-one-dimensional-convolution"></a>
#
# ### 一维卷积
#
# **卷积**用一个短滤波器——此处覆盖 3 天——沿窗口滑动，并记录其在每个位置检测到的内容。同一个滤波器会在所有位置重复使用，因此网络在第 5 天学到的模式无需再次学习，就能在第 50 天被识别。这使卷积网络比处理同一输入的全连接层小得多。每个位置的滤波相互独立，因此整个滑动过程可同时完成。
#
# `padding=1` 会在窗口两端各补一个零，使输出长度与输入相同。因此，以最后一天为中心的滤波器读取其右侧的填充位置，而非未来收益率——不会引入未来信息；但以更早日期为中心的滤波器会看到其中心之后的日期。这里没有问题，因为整个窗口都位于目标日期之前。`05_tcn` 构建的是严格因果版本，其中每个位置只能看到它之前的信息。


# %%
class CNNForecaster(nn.Module):
    def __init__(self, lookback: int, hidden_size: int):
        super().__init__()
        self.conv1 = nn.Conv1d(1, hidden_size // 2, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden_size // 2, hidden_size, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)


# %% [markdown]
# <a id="the-lstm"></a>
#
# ### LSTM
#
# **循环网络**逐日扫描窗口，并在每一步之间传递一个称为隐藏状态的向量。在第 $t$ 天，它将当日收益率与第 $t-1$ 天产生的隐藏状态结合，生成新的隐藏状态；最后一天之后的状态用于产生预测。**长短期记忆网络**（LSTM）是这一思路的标准形式：除隐藏状态外，它还保留第二个向量——细胞状态，并学习三个小型门控，分别决定向其中添加什么、擦除什么，以及暴露多少状态信息。正是这些门控使它能跨越数十个时间步保留信息，而普通循环网络会逐渐丢失这些信息。
#
# 这一设计带来了本 notebook 要测量的一项后果：第 $t$ 步必须等第 $t-1$ 步完成后才能开始，因此长度为 $T$ 天的窗口需要执行 $T$ 个相互依赖的操作，不受可用硬件数量影响。GPU 的速度优势来自同时运行数千个算术操作，而这种依次依赖的步骤链正是 GPU 无法加速的部分。本章第 13.1 节从架构角度论述这一点，下方的计时则在 notebook 中对其进行测量。


# %%
class LSTMForecaster(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


# %% [markdown]
# <a id="the-gru"></a>
#
# ### GRU
#
# **门控循环单元**（GRU）是一种更轻量的循环网络设计。它去掉单独的细胞状态，并将 LSTM 的遗忘门和输入门合并为一个更新门，因此每一步需要学习的权重更少。权重较少通常意味着它比 LSTM 更容易拟合小数据集。但它没有改变逐步扫描的方式：仍然是一天一天地处理窗口，因此各步骤之间仍存在相同的依赖关系。


# %%
class GRUForecaster(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(1, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        gru_out, _ = self.gru(x)
        return self.fc(gru_out[:, -1, :])


# %% [markdown]
# <a id="training-and-watching-two-losses-at-once"></a>
#
# ## 训练，并同时观察两种损失
#
# 对训练窗口完整遍历一次称为一个 **epoch**；下方循环运行 `EPOCHS` 个 epoch，每次都会打乱窗口，并按大小为 `BATCH_SIZE` 的批次更新权重。需要最小化的量是预测值与实际收益率之间的均方误差。
#
# 每个 epoch 结束时，也会在没有参与权重更新的验证区间上计算同一误差。只有同时记录两者，损失曲线才有解读意义。每当网络在训练窗口中发现某种结构，训练误差就会下降；收益率序列中存在大量只属于当时那些日期的结构，容量足够的网络会拟合它们，但这对预测之后的日期毫无帮助。验证误差可以判断训练误差的下降是否有意义。这里不会依据验证曲线选择模型：所有网络都会完整训练 `EPOCHS` 个 epoch，只观察曲线，不据此采取行动。


# %%
def evaluate_mse(model, X, y) -> float:
    """计算模型在一个数据区间上的均方误差，不更新权重。"""
    model.eval()
    with torch.no_grad():
        return float(nn.functional.mse_loss(model(X), y).item())


# %%
def train_model(model, X_train, y_train, epochs, batch_size, model_name, X_val=None, y_val=None):
    """原位训练模型，并返回逐 epoch 的训练损失和验证损失。"""
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    n_samples = len(X_train)
    history: dict[str, list[float]] = {"train": [], "val": []}
    for epoch in range(epochs):
        model.train()
        epoch_loss, n_batches = 0.0, 0
        indices = torch.randperm(n_samples, device=DEVICE)
        for i in range(0, n_samples, batch_size):
            batch_idx = indices[i : i + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(X_train[batch_idx]), y_train[batch_idx])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        train_loss = epoch_loss / n_batches
        history["train"].append(train_loss)
        if X_val is not None:
            history["val"].append(evaluate_mse(model, X_val, y_val))
        if (epoch + 1) % 10 == 0 or epoch == 0:
            tail = f", validation {history['val'][-1]:.6f}" if history["val"] else ""
            print(f"{model_name} epoch {epoch + 1}/{epochs}: training {train_loss:.6f}{tail}")
    return history


# %% [markdown]
# <a id="timing-one-training-step"></a>
#
# ### 测量一个训练步骤的时间
#
# 总训练时间无法很好地衡量架构的计算代价。同一 GPU 上运行的其他任务会拉长耗时；而当 `BATCH_SIZE` 为 32 时，每个 epoch 的大部分时间可能花在 Python 启动任务上，而非实际计算上，这会不公平地抬高或压低不同架构的耗时。
#
# 实际测量的是一个训练步骤——一次前向传播、一次反向传播和一次权重更新——在固定的 `BENCH_BATCH` 个窗口上所需的时间。前 `warmup` 步会丢弃，因为首次调用 GPU 内核需要进行内存分配和内核编译，后续调用不会重复这些开销。随后重复运行该步骤 `repeats` 次，并报告其中**最快**的一次。这里有意取最小值而非均值：单步真实计算代价构成测量下限，而调度器抢占、其他进程等因素只会增加耗时。GPU 计时使用 CUDA events，而非墙上时钟，因为 GPU 调用会在工作完成前就返回 Python；墙上时钟测到的是排队时间，而非实际运算时间。
#
# 结果仍取决于机器。应关注不同架构的耗时顺序以及窗口长度变化时顺序如何改变，不要把具体毫秒数当作架构固有属性。


# %%
BENCH_BATCH = 256


# %%
def benchmark_step(model, x, y, repeats: int = 100, warmup: int = 20) -> float:
    """返回观测到的最快单步耗时；结果仍会受机器负载影响。"""
    model.to(DEVICE)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    def _one_step() -> None:
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

    for _ in range(warmup):
        _one_step()

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _one_step()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        return min(times)

    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _one_step()
        times.append((time.perf_counter() - t0) * 1000.0)
    return min(times)


# %% [markdown]
# <a id="running-the-comparison"></a>
#
# ## 运行比较
#
# 下方字典保存的是模型构造器，而非已构建模型。每个构造器都会在循环内、重置随机种子后立即调用，因此四种网络的初始权重均来自相同的随机序列，也不会继承此前训练的架构留下的状态。

# %%
model_builders = {
    "MLP": lambda: MLPForecaster(LOOKBACK, HIDDEN_SIZE),
    "CNN": lambda: CNNForecaster(LOOKBACK, HIDDEN_SIZE),
    "LSTM": lambda: LSTMForecaster(HIDDEN_SIZE),
    "GRU": lambda: GRUForecaster(HIDDEN_SIZE),
}

results = {}


# %% [markdown]
# <a id="fit-each-architecture-then-score-it-on-the-held-back-stretch"></a>
#
# ### 拟合各个架构，再在保留区间上评分

# %%
for name, build in model_builders.items():
    seed_all(SEED)
    model = build()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nTraining {name} ({n_params:,} parameters)...")

    history = train_model(model, X_train_t, y_train_t, EPOCHS, BATCH_SIZE, name, X_val_t, y_val_t)

    model.eval()
    with torch.no_grad():
        predictions = model(X_test_t).cpu().numpy().flatten()
        actuals = y_test_t.cpu().numpy().flatten()

    mse = float(np.mean((predictions - actuals) ** 2))
    ic_info = cross_sectional_ic(actuals, predictions, test_dates, test_symbols)

    results[name] = {
        "mse": mse,
        "ic": ic_info["ic"],
        "ic_coverage": (ic_info["n_defined"], ic_info["n_total"]),
        "n_params": n_params,
        "history": history,
    }

# %% [markdown]
# <a id="time-a-step-for-each-architecture"></a>
#
# ### 测量各架构的单步时间
#
# 只有在所有网络拟合完毕后才开始计时，避免基准测试改变后续拟合所处的 GPU 状态。每次计时都会使用该架构下重新设定随机种子的网络，而不是训练完成的网络，因为训练过的网络与未训练网络每个步骤执行的运算相同。

# %%
for name, build in model_builders.items():
    seed_all(SEED)
    bench_model = build()
    n_bench = min(BENCH_BATCH, len(X_train_t))
    results[name]["step_ms"] = benchmark_step(bench_model, X_train_t[:n_bench], y_train_t[:n_bench])

# %% [markdown]
# <a id="what-each-architecture-cost-and-what-it-produced"></a>
#
# ## 各架构的代价与结果
#
# 每种架构占一行。**参数量**表示需要学习的权重数量；**单步时间**是上方测量的训练步骤耗时；**测试集 MSE**是最终区间上的平方误差，也就是训练时最小化的量。**IC**是上文定义的日均排序相关性；**IC 覆盖率**统计其有定义的测试日期数——如果网络对八只基金都预测同一个数值，当天就没有可供评分的排序。若覆盖率明显低于测试日期总数，就说明旁边的平均值只取自由网络自身行为选出的一个子集。
#
# 两列误差回答不同问题，结果可能不一致。某网络每天都预测得更接近零，因此平方误差较低，但基金排序可能不比随机猜测好；另一网络的排序可能略好，预测值却离实际收益率更远。应结合两列一起解读。

# %%
comparison_df = pl.DataFrame(
    [
        {
            "Model": name,
            "Parameters": r["n_params"],
            "Step time (ms)": round(r["step_ms"], 3),
            "Test MSE": round(r["mse"], 6),
            "IC": "undefined" if np.isnan(r["ic"]) else f"{r['ic']:.4f}",
            "IC coverage": f"{r['ic_coverage'][0]}/{r['ic_coverage'][1]}",
        }
        for name, r in results.items()
    ]
)
comparison_df

# %% [markdown]
# 无论两列误差的排序如何，这都只是一个信号近乎为零的目标下、一个八只基金面板的一次切分结果，不能据此偏好某种架构。次日收益率几乎不可预测，因此最小化平方误差主要依靠预测接近均值，而排序相关性也很小。Notebook 无法判断这些差异是否真实：这里只使用了一次切分和一个随机种子，也没有给任何均值附上区间。若要确认排序相关性的差异超过抽样噪声，需要重复切分并为每个均值计算标准误；这正是第 6 章 walk-forward 流程和案例研究 notebook 要做的事。
#
# 计算代价列更有信息量，因为它衡量的是架构本身的性质，而非样本中的偶然结果：逐日扫描窗口的网络需要执行一次性读取窗口的网络不必执行的工作。Notebook 的其余部分将继续分析这一列。

# %% [markdown]
# <a id="reading-the-two-loss-curves"></a>
#
# ### 解读两条损失曲线
#
# 每种架构占一个面板，四个面板使用相同坐标轴范围以便比较曲线高度；每张图展示合并后的八只基金次日收益率目标的逐 epoch 均方误差。实线表示网络正在最小化的训练误差；虚线表示验证窗口上的同一误差，这些窗口从未参与权重更新。
#
# 下方会出现三种可能的曲线形态。两条线同时下降，表示网络找到了能推广到未见日期的结构。两条线都保持平坦，表示网络没有发现有效结构，只能预测接近均值的数值——对于次日收益率目标，这是诚实的结果，并非失败。若实线下降而虚线**上升**，则表明网络正在拟合训练日期本身；虚线转向后，每增加一个 epoch，预测都会变差，尽管正在最小化的数值仍不断改善。最后一种形态正说明每个 epoch 多执行一次前向传播来计算第二条曲线是值得的：仅凭训练损失无法识别过拟合。

# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["grid_2x2"], sharex=True, sharey=True)

for ax, (name, r) in zip(axes.flat, results.items(), strict=True):
    epochs_axis = range(1, len(r["history"]["train"]) + 1)
    ax.plot(epochs_axis, r["history"]["train"], color=COLORS["blue"], label="Training")
    ax.plot(
        epochs_axis,
        r["history"]["val"],
        color=COLORS["amber"],
        linestyle="--",
        label="Validation",
    )
    ax.set_title(name, loc="left", fontsize="small")

for ax in axes[-1]:
    ax.set_xlabel("Epoch")
for ax in axes[:, 0]:
    ax.set_ylabel("Mean squared error")
axes.flat[0].legend(frameon=False, fontsize="small")

# 使用整张图的标题，因为每个坐标轴左侧的标题已标明对应架构。
fig.suptitle(
    "Training and validation error per epoch, by architecture",
    x=0.01,
    ha="left",
    color=COLORS["blue"],
    fontweight="semibold",
)
show_with_alt(
    fig,
    "Four panels, one per architecture, each plotting mean squared error against "
    "training epoch. Every panel carries a solid training curve and a dashed "
    "validation curve on shared axes, so the epoch at which the two separate is "
    "visible for each architecture.",
)

# %% [markdown]
# <a id="cost-against-error"></a>
#
# ### 计算代价与误差的关系
#
# 散点图以单步耗时为横轴、最终区间上的误差为纵轴，因此位于右侧较远处的架构必须以更低的误差证明其价值。这里采用平方误差而非排序相关性，因为平方误差在每个日期都有定义，而排序相关性并非如此。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])

for name, r in results.items():
    ax.scatter(r["step_ms"], r["mse"], s=60, color=COLORS["blue"], zorder=5)
    ax.annotate(
        name,
        (r["step_ms"], r["mse"]),
        textcoords="offset points",
        xytext=(0, -14 if name == "LSTM" else 10),
        ha="center",
    )
ax.set_xlabel("Time for one training step (ms)")
ax.set_ylabel("Mean squared error on the held-back stretch")
add_message_title(
    ax,
    "A costlier step buys no lower error here",
    subtitle="One forward pass, backward pass and weight update, timed on this machine",
)
show_with_alt(
    fig,
    "A scatter of four labelled points, one per architecture, with the time for a "
    "single training step in milliseconds across the horizontal axis and mean "
    "squared error on the held-back stretch up the vertical axis.",
)

# %% [markdown]
# 横向分布范围很大，纵向范围却很小：不同架构在单步代价上的差异，远比预测效果上的差异明显。对于几乎不可预测的目标，这是预期且有意义的结果——如果某个步骤的代价高出数倍，它就必须带来相应收益，但这里纵轴上看不到这样的收益。第 13 章接下来的主要工作，就是寻找能够保留准确度又无需逐步扫描的架构。

# %% [markdown]
# <a id="lengthening-the-window"></a>
#
# ## 加长窗口
#
# 上方的步骤耗时都在同一个窗口长度下测得，但这些测量意在说明计算代价如何随窗口增长；单一长度无法展示这一点。因此，我们会针对 `LOOKBACKS` 中的每种长度重新构建全连接网络和 LSTM，并再次计时。
#
# 两者的代价应呈现不同的增长趋势，原因可直接从代码看出，不必依赖测量结果。LSTM 的权重数量完全不依赖窗口长度——它对每一天应用相同的步骤——所以更长的窗口不会增加参数，却会按比例增加相互依赖的步骤。全连接网络则相反：其第一层对每个输入日都有一个权重，因此窗口变长会使这次矩阵乘法规模增大，而 GPU 可以将更大的矩阵乘法分配到各个核心上。下方面板将检验两种代价是否如这两种结构所预测的那样变化。
#
# 每种长度也会分别拟合网络，并在验证区间上评分，因此第二个问题——增加历史信息是否有价值——会与计算代价一起显示。两个面板都不会用于选择窗口长度。
#
# 为使扫描只改变一个因素，另外两项保持固定。按日期划分已固定验证日期；`SWEEP_FIRST_TARGET` 则固定样本区间的另一端：所有窗口长度都从最长窗口首次能够覆盖的日期开始构造样本，因此四种长度都在相同日期和相同数量的样本上拟合。若不这样做，较短窗口会各自多出数百个训练样本，误差差异就可能被误解为样本数量差异。

# %%
scaling_architectures = [
    ("MLP", MLPForecaster, lambda lb: {"lookback": lb, "hidden_size": HIDDEN_SIZE}),
    ("LSTM", LSTMForecaster, lambda _lb: {"hidden_size": HIDDEN_SIZE}),
]

scaling_results: dict[tuple[str, int], dict[str, float]] = {}
scaling_batches: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

# %%
SWEEP_FIRST_TARGET = max(LOOKBACKS) + HORIZON - 1

for lb in LOOKBACKS:
    lb_splits = create_panel_sequences(
        returns, SYMBOLS, lb, HORIZON, first_target_pos=SWEEP_FIRST_TARGET
    )
    X_tr, y_tr = to_tensor(lb_splits["X_train"]), to_tensor(lb_splits["y_train"])
    X_va, y_va = to_tensor(lb_splits["X_val"]), to_tensor(lb_splits["y_val"])
    scaling_batches[lb] = (X_tr, y_tr)

    for arch_name, ModelCls, kwargs_for in scaling_architectures:
        seed_all(SEED)
        model = ModelCls(**kwargs_for(lb))
        history = train_model(
            model, X_tr, y_tr, EPOCHS, BATCH_SIZE, f"{arch_name}-{lb}", X_va, y_va
        )
        scaling_results[(arch_name, lb)] = {
            "train_mse": history["train"][-1],
            "val_mse": history["val"][-1],
        }

# %% [markdown]
# <a id="time-a-step-at-each-window-length"></a>
#
# ### 测量不同窗口长度下的单步时间
#
# 与前文相同，计时使用重新设定随机种子的网络，因此会在所有拟合完成后统一运行，而非穿插在拟合过程中。

# %%
for lb in LOOKBACKS:
    X_tr, y_tr = scaling_batches[lb]
    for arch_name, ModelCls, kwargs_for in scaling_architectures:
        seed_all(SEED)
        model = ModelCls(**kwargs_for(lb))
        n_bench = min(BENCH_BATCH, len(X_tr))
        scaling_results[(arch_name, lb)]["time"] = benchmark_step(
            model, X_tr[:n_bench], y_tr[:n_bench]
        )

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

for arch, color in (("MLP", COLORS["blue"]), ("LSTM", COLORS["amber"])):
    axes[0].plot(
        LOOKBACKS,
        [scaling_results[(arch, lb)]["time"] for lb in LOOKBACKS],
        "o-",
        color=color,
        label=arch,
    )
    axes[1].plot(
        LOOKBACKS,
        [scaling_results[(arch, lb)]["train_mse"] for lb in LOOKBACKS],
        "o-",
        color=color,
        label=arch,
    )
    axes[1].plot(
        LOOKBACKS,
        [scaling_results[(arch, lb)]["val_mse"] for lb in LOOKBACKS],
        "o--",
        color=color,
    )

axes[0].set_xlabel("Window length (days)")
axes[0].set_ylabel("Time for one training step (ms)")
add_message_title(
    axes[0],
    "Time for one training step against window length",
    subtitle="Minimum of repeated warmed-up steps, timed on this machine",
)
axes[0].legend(frameon=False, fontsize="small")

axes[1].set_yscale("log")
axes[1].set_xlabel("Window length (days)")
axes[1].set_ylabel("Mean squared error, log scale")
add_message_title(
    axes[1],
    "Training and validation error at each window length",
    subtitle="Training solid, validation dashed, after the last epoch",
)
axes[1].legend(frameon=False, fontsize="small")

show_with_alt(
    fig,
    "Two panels sharing a horizontal axis of window length in days. The left panel "
    "plots the time for one training step for the fully connected network and the "
    "LSTM; the right panel plots each one's training error as a solid line and its "
    "validation error as a dashed line, on a logarithmic scale.",
)

# %% [markdown]
# 两个面板合在一张图中呈现了本 notebook 的论点，它们从不同角度说明窗口变长的影响。
#
# 左图中，在测量的每种长度下，循环网络都比全连接网络慢；循环网络的代价随窗口增长，而全连接网络的代价基本保持平坦。这就是顺序计算带来的代价：窗口变长会让循环网络多执行相互依赖的步骤，而对全连接网络而言，只是第一层变宽、矩阵乘法规模增大。
#
# 应关注两条曲线的数值水平及其间距，而非精确斜率。这里每个步骤仅需几毫秒，即使对预热后的重复步骤取最小值，测量仍会受机器上其他任务影响；在负载较高的机器上重复同一扫描，左图会明显更嘈杂，架构快慢的顺序仍在，但单调性可能消失。
#
# 右图中，每种架构的两条曲线都会分开，而不是一起下降。窗口变长会为全连接网络增加输入槽位，从而增加其精确拟合训练日期的能力，因此训练误差随之下降；但它要预测的验证误差并未跟着下降。无论窗口多长，循环网络的权重保持不变，因此没有额外容量可用，两条曲线都保持平坦。两种架构都没有将额外历史信息转化为更好的预测。训练曲线与验证曲线之间的差距，就是那部分并不真实的误差下降；若只看左图而不看右图，就会把计算资源花在这部分收益上。
#
# **本结果无法证明什么。** 对一个八只基金面板进行一次按时间顺序的切分，不能据此形成关于哪种架构更擅长预测金融数据的可靠结论。第 6 章介绍了提出此类结论所需的 walk-forward 流程，案例研究 notebook 则应用了该流程。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **使用相同输入和训练流程比较架构。** 本 notebook 中的窗口、数据划分、优化器、epoch 数量和随机种子均相同，因此结果表两行之间的差异来自架构，而非实验条件。建立这样的可比设置是大部分工作；省略它就会导致不同架构比较得出互相矛盾的结论。
# 2. **从第一次运行起，就将验证误差与训练误差并列记录。** 仅凭训练曲线无法区分网络是在学习还是在记忆，而两者看起来都像是取得了进展。第二条曲线每个 epoch 只多花一次前向传播的代价。
# 3. **依据目标日期放置样本，并按预测期限设置隔离期。** 决定样本归属的边界取决于目标落在哪一天，而非窗口从哪一天开始。输入窗口回溯到边界之前不构成泄漏——在决策时，模型已经拥有这些历史信息。真正的泄漏是训练目标在模型后续评分日期才确定，因此训练数据必须在第一个验证目标之前 `HORIZON` 天截止。对于这两项选择，程序都不会发出警告：模型会照常训练并计算得分，错误的划分只会悄然带来乐观偏差。
# 4. **测量单步时间，而非整个运行时间。** 在共享硬件上测得的总训练时间，反映的邻近任务与架构本身同样多。预热后多次测量并取最小值，能让不同架构之间的单步时间可比，也足以用于不同窗口长度之间的比较。
# 5. **顺序架构与并行架构随窗口长度的扩展方式不同，原因体现在代码中。** 循环网络每天执行相同的步骤，因此窗口越长，依赖步骤越多，但参数数量不变。全连接网络则通过加宽第一层来处理更长窗口，相当于执行一次更大的矩阵乘法。第 13 章后续架构尝试保留循环网络对序列的处理能力，同时省去逐步扫描的代价：N-BEATS 采用分解方法（`02_nbeats_interpretable`），注意力机制则并行比较每一对位置（`04_transformers`）。
# 6. **容量更大、输入更多，不代表信息更多。** 窗口加长会为全连接网络增加参数，也会给它更多空间拟合训练日期，但并没有带来更多可发现的信号，两条误差曲线因此分离。对于次日收益率这类结构很少的目标，无法随窗口增长容量的架构，其训练误差反而更诚实。
#
# **已知局限。** 这里仅使用八只基金的一次按时间顺序切分、一个目标预测期限和一个随机种子，也未搜索超参数，因此不能据此判断哪种架构预测更好；排序相关性本身也小得不足以支撑这种比较。计时结果取决于当前机器和 PyTorch 构建版本；更换硬件后，架构之间的耗时顺序和扩展趋势仍然保留，但具体毫秒数不会保持不变。此外，基于八只基金计算的秩相关系数较粗糙：任意一只基金的名次变化都可能带来较大影响，因此即使求平均之前，日度数值也已较为嘈杂。
#
# **下一步**：`02_nbeats_interpretable` 将构建第一种旨在保留准确度、同时避免逐步扫描的架构。
