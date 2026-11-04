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
# <a id="path-signatures-for-time-series-feature-engineering"></a>
#
# # 用路径签名构造时间序列特征
#
# **第 9 章 | 第 9.2 节**
#
# **Docker 镜像**：`ml4t-py312`
#
# > **需要 Docker**：本 Notebook 使用 `esig`，这是仅支持 x86 的程序包，默认环境中不含该依赖。请使用：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 09_model_based_features/06_path_signatures.py
# > ```
#
# 价格窗口是一个序列，而多数特征会丢弃序列的先后顺序：无论每日价格以何种顺序出现，均值、标准差和
# 总收益都相同。**路径签名**是一种保留序列顺序的汇总方法。它可以将任意长度的窗口转换为固定长度
# 向量；即使两个窗口的汇总统计量相同，只要路径形状不同，向量也会不同。
#
# **学习目标**
#
# - 说明路径签名的计算内容，以及为何第一层表示总变化、第二层记录哪个坐标先发生变化。
# - 构建用于计算签名的路径，包括时间坐标，以区分先涨后跌和先跌后涨。
# - 选择截断深度和签名形式，并说明每种选择会产生多少个特征。
# - 在同一组窗口及多个资产上，将签名特征与手工构造的形状特征比较，并避免过度解读单次切分结果。
#
# **书中对应内容**
#
# 第 9 章第 9.2 节（转换信号以揭示隐藏结构）。
#
# **前置条件**
#
# 先阅读 `04_kalman_filter` 和 `05_spectral_features`，了解本章另外两种序列汇总方法；再阅读
# `06_strategy_definition/02_cv_foundations`，了解重叠窗口在数据切分边界上为何需要间隔。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""路径签名：保留窗口内先后顺序的序列特征。"""

import warnings

# py312 镜像将 kaleido 0.2.1 与 plotly 6 配套使用，导入时会产生六条弃用警告。它们每次运行都会出现，
# 与数据无关，否则会写入第一个单元的输出；这里根据类别和触发警告的两个模块进行屏蔽。
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    module=r"(plotly\.io\._kaleido|kaleido\.scopes\.plotly)",
)

import importlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from ml4t.diagnostic.metrics import pooled_ic
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"
WINDOW_SIZE = 20
FORECAST_HORIZON = 5
SIGNATURE_DEPTH = 3
SEED = 42

# %%
set_global_seeds(SEED)

try:
    esig = importlib.import_module("esig")
except ImportError as exc:
    raise ImportError(
        "`esig` is not available in the current image.\n"
        "This notebook runs in the `ml4t-py312` image:\n"
        "  docker compose --profile py312 run --rm py312 \\\n"
        "      python 09_model_based_features/06_path_signatures.py"
    ) from exc

# %% [markdown]
# <a id="what-a-signature-is"></a>
#
# ## 路径签名的含义
#
# 设路径 $X$ 有 $d$ 个坐标，并在某一区间内变化。它的**路径签名**是沿路径计算的所有迭代积分的集合：
#
# $$S(X)^{i_1, \ldots, i_k} = \int_{0 < t_1 < \cdots < t_k < T} dX_{t_1}^{i_1} \cdots dX_{t_k}^{i_k}$$
#
# 即使不了解完整定义，也可以直观理解前两层。
#
# **第一层**包含 $d$ 项，每个坐标各一项，表示该坐标在窗口内的总变化。若坐标表示价格，该项就是窗口收益。
#
# **第二层**包含 $d^2$ 项。$S^{i,j}$ 与其镜像项 $S^{j,i}$ 的差，等于路径在坐标 $i$ 和 $j$ 平面上
# 扫过的有符号面积的两倍；面积的正负表示路径绕环的方向。这一层包含汇总统计量无法表达的信息，因为
# 分别计算各个坐标的统计量完全看不到路径绕行。
#
# **第三层及更高层**记录更细致的路径几何结构，但特征数量按 $d^k$ 增长。
#
# 将路径签名作为特征时，有两个性质值得注意。只有路径形状改变，签名才会改变；路径走得快或慢不会影响
# 结果，因此这些特征不取决于窗口包含多少个观测。另外，不同路径会产生不同签名，构造过程本身不会丢失
# 信息；信息损失来自截断所舍弃的部分。

# %% [markdown]
# <a id="depth-and-the-two-forms"></a>
#
# ## 深度与两种形式
#
# | 深度 | $d$ 维路径的项数 | 该层新增的信息 |
# |---|---|---|
# | 1 | $d$ | 每个坐标的总变化 |
# | 2 | $d^2$ | 哪个坐标先变化，以及变化幅度 |
# | 3 | $d^3$ | 三次运动的先后次序，因此可以记录反转和加速 |
#
# `esig` 还会返回常数第 0 层，因此 $d$ 维路径的 $K$ 阶签名共有 $1 + \sum_{k=1}^{K} d^k$ 项。
# 当 $d = 3$、深度为 3 时，共 40 项；当 $d = 5$ 时，共 156 项。
#
# **对数签名**以更小的集合保留相同信息。完整签名满足代数恒等关系，因此许多项可由其他项确定；对数签名
# 每个独立方向仅保留一项，并舍弃其余项。将签名作为模型输入时宜用这种形式，因为冗余项会增加特征列数，
# 却不会带来可供学习的新信息。

# %% [markdown]
# <a id="why-the-path-needs-a-time-coordinate"></a>
#
# ## 路径为何需要时间坐标
#
# 不包含时间坐标时，一段先涨到峰值、再跌回起点的窗口，与一段从未变化的窗口具有相同的第一层签名：
# 所有坐标的总变化均为零。对此的修正方法是在路径中加入一个从 0 到 1 匀速递增的坐标。时间和价格组成的
# 两个第二层项之差，等于价格路径与起点、终点连线之间的有符号面积的两倍。该面积是路径相对弦线的累计
# 偏离量，可区分窗口内大部分时间位于直线之上或之下的情形；面积大小还表示偏离幅度及持续时间。
#
# 该面积不能说明变动发生的时间。给定高度的三角形路径无论在窗口前段还是后段达到峰值，只要起点和终点
# 相同，所围面积就相同，因此相应项也相同。变动时间的信息要到第三层才会出现，这也是深度超过二阶有时
# 值得增加特征列的原因之一。
#
# 下方构造的路径有三个坐标：时间、相对窗口起点的价格，以及相对窗口起点的成交量。后两项都在窗口内
# 归一化，因此不会引入窗口之外的信息；它们之间的第二层项则表示成交量是否先于价格变动。

# %% [markdown]
# <a id="reading-one-term-out-of-a-signature"></a>
#
# ## 从路径签名中读取单个项
#
# `esig` 将二阶签名作为一维数组返回：先是值为 1 的常数项，再是 $d$ 个第一层项，最后按行优先顺序排列
# $d^2$ 个第二层项。因此，表示坐标 $i$ 后接坐标 $j$ 的项位于 $1 + d + i\,d + j$ 处，而
# `esig.sigkeys` 会按同一顺序打印标签。下方辅助函数根据坐标对读取指定项；本 Notebook 中所有对第二层
# 的解读均通过该函数完成。

# %%
TIME, PRICE, VOLUME = 0, 1, 2  # 下方所构造路径的坐标
PATH_DIMENSION = 3


def level_two(signature: np.ndarray, first: int, second: int, dimension: int) -> float:
    """返回第二层中坐标 *first* 后接坐标 *second* 的项。"""
    return float(signature[1 + dimension + first * dimension + second])


def signed_area(signature: np.ndarray, first: int, second: int, dimension: int) -> float:
    """返回路径在两个坐标平面上所扫过的有符号面积的两倍。

    符号表示两个坐标共同勾勒的环路方向，结合了二者变化的次序和方向。如果 *second* 参数是单调递增的
    时间坐标，含义会简单一些：若第一个坐标在窗口内大部分时间位于连接自身首尾的直线上方，则结果为正。
    """
    return level_two(signature, first, second, dimension) - level_two(
        signature, second, first, dimension
    )


# %% [markdown]
# <a id="the-data"></a>
#
# ## 数据

# %%
SYMBOLS = ["SPY", "QQQ", "IWM", "EFA"]

etfs = (
    load_etfs(symbols=SYMBOLS)
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
    .sort(["symbol", "timestamp"])
)
print(f"Symbols: {etfs['symbol'].unique().sort().to_list()}")
print(f"Sessions: {etfs['timestamp'].min()} to {etfs['timestamp'].max()}, {etfs.height:,} rows")


# %%
def build_paths(
    frame: pl.DataFrame, window_size: int, horizon: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将重叠窗口构造成（时间、价格、成交量）路径，并计算每个窗口的前向收益。

    每个坐标都相对于其窗口*内部*的第一个观测进行归一化，因此路径只使用窗口内数据。若对全样本计算
    某项统计量，例如成交量的 z 分数，就会把后续所有时段的信息引入更早的各个路径。
    """
    frame = frame.sort("timestamp").with_columns(
        forward_return=pl.col("close").pct_change(horizon).shift(-horizon)
    )

    closes = frame["close"].to_numpy()
    volumes = frame["volume"].to_numpy().astype(float)
    forward = frame["forward_return"].to_numpy()
    stamps = frame["timestamp"].to_numpy()

    time_axis = np.linspace(0, 1, window_size).reshape(-1, 1)
    paths, targets, ends = [], [], []

    for start in range(len(frame) - window_size - horizon + 1):
        stop = start + window_size
        price = closes[start:stop]
        volume = np.maximum(volumes[start:stop], 1.0)  # 成交量为零会导致对数无法计算

        paths.append(
            np.hstack(
                [
                    time_axis,
                    ((price - price[0]) / price[0]).reshape(-1, 1),
                    (np.log(volume) - np.log(volume[0])).reshape(-1, 1),
                ]
            )
        )
        targets.append(forward[stop - 1])
        ends.append(stamps[stop - 1])

    paths, targets, ends = np.array(paths), np.array(targets), np.array(ends)
    usable = ~np.isnan(targets)
    return paths[usable], targets[usable], ends[usable]


spy_paths, spy_targets, spy_ends = build_paths(
    etfs.filter(pl.col("symbol") == "SPY"), WINDOW_SIZE, FORECAST_HORIZON
)
print(f"SPY: {len(spy_paths):,} windows of shape {spy_paths.shape[1:]}")
print(f"Forward returns: mean {spy_targets.mean():.4f}, standard deviation {spy_targets.std():.4f}")

# %% [markdown]
# <a id="two-paths-that-end-in-the-same-place"></a>
#
# ## 终点相同的两条路径
#
# 要直观理解路径签名增加了什么，可以绘制两段起点和终点相同、中间过程不同的窗口，并读取其第一层和
# 第二层项。它们均为真实 SPY 窗口：在终点与起点相差不超过 `FLAT_RETURN` 的窗口中，选取截至中点分别
# 涨幅最大和跌幅最大的两个窗口。

# %%
window_returns = np.array(
    [path[-1, 1] for path in spy_paths]
)  # 窗口收益，亦即价格坐标的第一层项
midpoint_returns = np.array([path[WINDOW_SIZE // 2, 1] for path in spy_paths])

FLAT_RETURN = 0.002  # 窗口终点与起点接近到何种程度，才算符合条件

flat = np.where(np.abs(window_returns) < FLAT_RETURN)[0]
# 从中选取截至中点分别朝两个方向变化最远的窗口，使图中突出变化对比，而非偶然满足条件的首对窗口。
example = {
    "Rose then fell": spy_paths[flat[np.argmax(midpoint_returns[flat])]],
    "Fell then rose": spy_paths[flat[np.argmin(midpoint_returns[flat])]],
}

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"], sharey=True)

for ax, (label, path) in zip(axes, example.items()):
    ax.plot(path[:, 0], path[:, 1] * 100, linewidth=1.5, color=COLORS["blue"])
    ax.plot(
        [path[0, 0], path[-1, 0]],
        [path[0, 1] * 100, path[-1, 1] * 100],
        linestyle="--",
        linewidth=1,
        color=COLORS["negative"],
        label="Straight line from open to close",
    )
    ax.set_title(label)
    ax.set_xlabel("Position in the window")
axes[0].set_ylabel("Price relative to the window open, percent")
axes[0].legend(fontsize=7, loc="lower left")

fig.suptitle("Same start, same end, opposite level-two terms")
show_with_alt(
    fig,
    "Two panels showing the price path of one twenty-session window each, measured "
    "relative to where the window opened, on a shared vertical scale. Both start and end "
    "at about zero, marked by a dashed line joining each window's open to its close. The "
    "left path rises several percent above that line through the middle of the window and "
    "comes back; the right path falls further below it and comes back.",
)

# %%
comparison = []
for label, path in example.items():
    depth_two = esig.stream2sig(path, 2)
    comparison.append(
        {
            "window": label,
            "level one, price": float(esig.stream2sig(path, 1)[1 + PRICE]),
            "time then price": level_two(depth_two, TIME, PRICE, PATH_DIMENSION),
            "price then time": level_two(depth_two, PRICE, TIME, PATH_DIMENSION),
            "signed area": signed_area(depth_two, PRICE, TIME, PATH_DIMENSION),
        }
    )
display(pd.DataFrame(comparison))

# %% [markdown]
# 两者的第一层项都接近零，这正是关键：根据窗口收益构造的特征无法将两者区分开来。时间与价格配对的
# 两个第二层项在两个窗口之间互换位置；它们的差即路径与图中虚线之间的有符号面积的两倍。大部分时间
# 位于直线之上的窗口为正，位于直线之下的窗口为负。

# %% [markdown]
# <a id="computing-the-features"></a>
#
# ## 计算特征


# %%
def signature_features(paths: np.ndarray, depth: int, log_form: bool) -> np.ndarray:
    """计算路径签名或对数签名，每条路径对应一行。"""
    transform = esig.stream2logsig if log_form else esig.stream2sig
    return np.array([transform(path, depth) for path in paths])


spy_signatures = signature_features(spy_paths, SIGNATURE_DEPTH, log_form=False)
spy_logsignatures = signature_features(spy_paths, SIGNATURE_DEPTH, log_form=True)

print(f"Full signature at depth {SIGNATURE_DEPTH}: {spy_signatures.shape[1]} terms per window")
print(f"Log-signature at depth {SIGNATURE_DEPTH}: {spy_logsignatures.shape[1]} terms per window")

# %% [markdown]
# <a id="what-to-compare-against"></a>
#
# ## 对比基准
#
# 路径签名只有与人们从相同窗口构造出的特征对比才有参考价值。下方七项是直接的基准，它们共同覆盖
# 收益、变异程度、方向变化、窗口路径长度及其相对于极值的偏离程度。


# %%
def shape_features(paths: np.ndarray) -> np.ndarray:
    """对相同窗口构造七项手工汇总特征，作为对比基准。"""
    rows = []
    for path in paths:
        price = path[:, 1]
        steps = np.diff(price)
        midpoint = len(price) // 2
        rows.append(
            [
                price[-1] - price[0],  # 窗口收益
                np.std(steps),  # 日度变动的波动程度
                (price[-1] - price[midpoint]) - (price[midpoint] - price[0]),  # 变动速度的改变
                np.max(price) - price[-1],  # 收盘价距窗口最高点的距离
                price[-1] - np.min(price),  # 收盘价距窗口最低点的距离
                np.mean(price) - np.median(price),  # 经过水平的非对称性
                np.sum(np.abs(steps)),  # 累积路径长度
            ]
        )
    return np.array(rows)


spy_shape = shape_features(spy_paths)
print(f"Hand-built features: {spy_shape.shape[1]} per window")

# %% [markdown]
# <a id="splitting-overlapping-windows"></a>
#
# ## 切分重叠窗口
#
# 连续窗口除了一个观测外其余均重叠，且每个目标值都覆盖到窗口结束后 `FORECAST_HORIZON` 个交易时段。
# 因此，若只按一个索引切分，训练侧窗口的目标值可能来自测试侧交易时段。为避免这种泄漏，每个边界处
# 都要留出“窗口长度加预测期限再减一”的间隔。

# %%
PURGE = WINDOW_SIZE + FORECAST_HORIZON - 1
TRAIN_SHARE, VALIDATION_SHARE = 0.7, 0.15


def split_indices(n: int) -> dict[str, slice]:
    """返回训练、验证和测试切片，并在各边界处加入清除间隔。"""
    train_end = int(TRAIN_SHARE * n)
    validation_start = train_end + PURGE
    validation_end = validation_start + int(VALIDATION_SHARE * n)
    return {
        "train": slice(0, train_end),
        "validation": slice(validation_start, validation_end),
        "test": slice(validation_end + PURGE, n),
    }


spy_splits = split_indices(len(spy_paths))
print(
    "SPY windows: "
    + ", ".join(
        f"{name} {len(range(*part.indices(len(spy_paths)))):,}" for name, part in spy_splits.items()
    )
    + f"; {2 * PURGE} dropped at the two boundaries"
)

# %% [markdown]
# <a id="the-comparison-over-four-symbols"></a>
#
# ## 四个标的上的比较
#
# 一个标的上的一次切分会产生三个分数，却没有可供衡量离散程度的基准，因此无法解读两种方法之间的差异。
# 在四个标的上执行相同比较，会得到四组配对差异。这个数量仍然较少，但至少能够衡量差异的离散程度。
#
# 学习器是参数固定的梯度提升树集成，在这里仅用于衡量特征所携带的信息，并非可直接交付的模型。模型
# 调优将在第 12 章讨论。


# %%
def evaluate(features: np.ndarray, targets: np.ndarray, splits: dict[str, slice]) -> dict:
    """在训练切片上拟合，并报告测试切片上的拟合度和排序相关性。"""
    model = GradientBoostingRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.1, random_state=SEED
    )
    model.fit(features[splits["train"]], targets[splits["train"]])
    predictions = model.predict(features[splits["test"]])
    return {
        "train_r2": r2_score(targets[splits["train"]], model.predict(features[splits["train"]])),
        "test_r2": r2_score(targets[splits["test"]], predictions),
        "test_ic": pooled_ic(predictions, targets[splits["test"]]),
        "model": model,
    }


# %%
FEATURE_SETS = ["hand-built", "log-signature", "both"]

per_symbol = []
fitted = {}
for symbol in SYMBOLS:
    paths, targets, _ = build_paths(
        etfs.filter(pl.col("symbol") == symbol), WINDOW_SIZE, FORECAST_HORIZON
    )
    hand = shape_features(paths)
    signature = signature_features(paths, SIGNATURE_DEPTH, log_form=True)
    splits = split_indices(len(paths))

    for name, matrix in zip(FEATURE_SETS, [hand, signature, np.hstack([hand, signature])]):
        outcome = evaluate(matrix, targets, splits)
        per_symbol.append(
            {
                "symbol": symbol,
                "features": name,
                "train R2": outcome["train_r2"],
                "test R2": outcome["test_r2"],
                "test IC": outcome["test_ic"],
            }
        )
        fitted[(symbol, name)] = outcome["model"]

results = pd.DataFrame(per_symbol)
display(results.pivot(index="symbol", columns="features", values="test IC").round(4))

# %%
paired = results.pivot(index="symbol", columns="features", values="test IC")
difference = paired["both"] - paired["hand-built"]
print("Test IC, both feature sets minus the hand-built ones alone:")
print(f"  per symbol: {', '.join(f'{s} {d:+.4f}' for s, d in difference.items())}")
print(
    f"  mean {difference.mean():+.4f}, standard deviation of the differences {difference.std():.4f}"
)
print(
    f"  symbols where adding signatures raised the IC: {(difference > 0).sum()} of {len(difference)}"
)

# %% [markdown]
# 阅读最后一行时应同时查看均值。该比较能说明，在四个标的、每个标的各进行一次切分的情况下，加入签名项
# 后排序相关性提高的频率；差异的离散程度则显示单个标的的结果可能偏离四者的平均值多远。它无法确立
# 普遍排序：四个配对观测及其较大离散程度，不足以区分两组特征；而且此处的比较并非为此设计，因为每个
# 标的只贡献一次切分，而不是跨切分的结果分布。
#
# 拟合统计量揭示了问题的另一面。对每个标的和每组特征而言，样本外 $R^2$ 接近零或低于零，是日收益
# 预测中的常见情况；因此这里解读的是排序相关性，而不是拟合优度。

# %%
display(results.pivot(index="symbol", columns="features", values="test R2").round(4))

# %% [markdown]
# <a id="where-the-model-looks"></a>
#
# ## 模型使用了哪些特征
#
# 不纯度重要性是某一列带来的切分准则总降幅，并按到达各切分的样本数量加权。它不是切分次数：在根节点
# 使用一次的特征列，得分可能高于在树深处使用十次的特征列。该度量只描述当前拟合模型及其窗口，不表示
# 哪些特征导致了收益；如果另一列携带相同信息，该列的得分也可能较低。

# %%
combined_model = fitted[("SPY", "both")]
n_hand = spy_shape.shape[1]
importances = combined_model.feature_importances_
labels = [f"hand {i}" for i in range(n_hand)] + [
    f"signature {i}" for i in range(spy_logsignatures.shape[1])
]

fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

ax = axes[0]
ax.bar(
    ["Hand-built", "Log-signature"],
    [importances[:n_hand].sum(), importances[n_hand:].sum()],
    color=[COLORS["blue"], COLORS["copper"]],
)
ax.set_ylabel("Total impurity reduction")
ax.set_title("Share of the impurity reduction by family")

ax = axes[1]
TOP_TERMS = 15
order = np.argsort(importances)[-TOP_TERMS:]
ax.barh(
    [labels[i] for i in order],
    importances[order],
    color=[COLORS["blue"] if i < n_hand else COLORS["copper"] for i in order],
)
ax.set_xlabel("Impurity reduction")
ax.set_title(f"The {TOP_TERMS} highest-importance columns")
ax.tick_params(axis="y", labelsize=6)

fig.suptitle("Both families are used, and neither dominates the importance")
per_column = {
    "hand-built": importances[:n_hand].sum() / n_hand,
    "log-signature": importances[n_hand:].sum() / (len(importances) - n_hand),
}
show_with_alt(
    fig,
    "Two panels for the SPY model fitted on both feature families. The left panel has two "
    "bars, one per family, of comparable height with the signature family somewhat taller. "
    "The right panel is a horizontal bar chart of the fifteen highest-importance columns, "
    "with hand-built and signature columns interleaved rather than separated.",
)

# %%
print(
    "Mean impurity reduction per column: "
    + ", ".join(f"{name} {value:.4f}" for name, value in per_column.items())
)

# %% [markdown]
# 将左侧面板与特征列数量结合解读，再比较重要性排名。对数签名的特征列数是手工特征的两倍，因此其总
# 重要性占比更高，部分原因是它提供了更多列。上方的每列平均重要性则不受列数影响。

# %% [markdown]
# <a id="across-assets-not-just-across-time"></a>
#
# ## 跨资产而不只是跨时间
#
# 将相同构造同时应用于多个资产时，每个资产的累计收益各占一个坐标。第二层会对两个资产进行配对，而
# 相同的有符号面积则描述这两个累计收益在平面上共同形成的环路。
#
# 面积符号不能简单解读为哪个资产先变动。环路方向由两个变动的顺序及其方向共同决定：若第一个资产下跌、
# 随后第二个上涨，环路方向就与两者都上涨但顺序不变的情况相反。下方四种情形具体展示这一点，也说明
# 后续统计的是正面积数量，而不是一个资产领先的窗口数量。

# %%
CASE_STEPS = 40
case_time = np.linspace(0, 1, CASE_STEPS).reshape(-1, 1)


def two_step_path(first_move: float, second_move: float) -> np.ndarray:
    """构造一条路径：前半段变动第一个坐标，后半段变动第二个坐标。"""
    half = CASE_STEPS // 2
    one, two = np.zeros(CASE_STEPS), np.zeros(CASE_STEPS)
    one[:half] = np.linspace(0, first_move, half)
    one[half:] = first_move
    two[half:] = np.linspace(0, second_move, CASE_STEPS - half)
    return np.hstack([case_time, one.reshape(-1, 1), two.reshape(-1, 1)])


display(
    pd.DataFrame(
        [
            {
                "first coordinate moves": "up" if a > 0 else "down",
                "second coordinate moves": "up" if b > 0 else "down",
                "order": "first, then second",
                "signed area": signed_area(
                    esig.stream2sig(two_step_path(a, b), 2), 1, 2, PATH_DIMENSION
                ),
            }
            for a in (0.05, -0.05)
            for b in (0.05, -0.05)
        ]
    )
)


# %%
def cross_asset_paths(frame: pl.DataFrame, symbols: list[str], window_size: int):
    """坐标由时间和每个标的一条累计收益序列组成的窗口。"""
    wide = (
        frame.pivot(on="symbol", index="timestamp", values="close").sort("timestamp").drop_nulls()
    )
    wide = wide.with_columns(
        [(pl.col(symbol).pct_change()).alias(f"{symbol}_return") for symbol in symbols]
    ).drop_nulls()

    returns = wide.select([f"{symbol}_return" for symbol in symbols]).to_numpy()
    stamps = wide["timestamp"].to_numpy()
    time_axis = np.linspace(0, 1, window_size).reshape(-1, 1)

    paths, ends = [], []
    for start in range(len(wide) - window_size + 1):
        block = returns[start : start + window_size]
        paths.append(np.hstack([time_axis, np.cumsum(block, axis=0)]))
        ends.append(stamps[start + window_size - 1])
    return np.array(paths), np.array(ends)


CROSS_ASSET_DEPTH = 2  # 超前-滞后项位于第二层；跨资产时坐标数 d 会更大

cross_paths, cross_ends = cross_asset_paths(etfs, SYMBOLS, WINDOW_SIZE)
print(f"Cross-asset windows: {len(cross_paths):,}, path dimension {cross_paths.shape[2]}")

# %%
cross_dimension = cross_paths.shape[2]
# 坐标 0 表示时间，因此每个标的的坐标索引等于它在 SYMBOLS 中的位置加一。
LEADER, FOLLOWER = SYMBOLS.index("QQQ") + 1, SYMBOLS.index("SPY") + 1

lead_lag = np.array(
    [
        signed_area(esig.stream2sig(path, CROSS_ASSET_DEPTH), LEADER, FOLLOWER, cross_dimension)
        for path in cross_paths
    ]
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.plot(cross_ends, lead_lag, linewidth=0.6, color=COLORS["blue"])
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_ylabel("Signed area, QQQ against SPY")
ax.set_xlabel("Session the window ends")
ax.set_title("The signed area changes sign constantly and has no persistent direction")
show_with_alt(
    fig,
    "A single series over the whole sample showing the signed area between the QQQ and SPY "
    "cumulative return paths inside each twenty-session window. It oscillates around zero "
    "with no visible trend, with its widest swings in early 2020.",
)

# %%
print(f"Windows with a positive signed area: {(lead_lag > 0).sum():,} of {len(lead_lag):,}")
print(f"Mean signed area: {lead_lag.mean():+.5f}, standard deviation {lead_lag.std():.5f}")

# %% [markdown]
# 面积几乎平均分布于正负两侧，均值也接近零，这正是两个走势相近的宽基股票指数应有的结果：其路径
# 会反复交叉，而非持续沿同一方向围成环路。该项是一个随窗口改变符号的条件输入；若要将单个窗口的符号
# 解读为“QQQ 领先”，还必须知道两个资产各自的变动方向，单看符号无法确定这一点。

# %% [markdown]
# <a id="when-a-signature-is-worth-the-trouble"></a>
#
# ## 何时值得使用路径签名
#
# **路径形状必须与信号有关。** 路径签名按几何形状区分窗口，因此适用于几何结构本身就是信号的场景：
# 例如交易时段内的执行时点、形成特征性日内形态的对冲资金流，以及终点相同但分别呈现缓慢趋势或急剧
# 反转的两种路径。
#
# **窗口长度必须既足以体现路径形状，又能代表单一形状。** 20 个日频交易时段属于较短窗口；该方法通常
# 应用于日内窗口。
#
# **计算成本取决于维度，而非序列长度。** 签名项数量随坐标数按 $d^K$ 增长，而观测数增加几乎不影响
# 计算成本。向路径中加入一个资产代价较高；增加观测值的成本则近乎为零。由于签名对重新参数化保持不变，
# 观测间隔不均匀也不会造成问题。
#
# **从二阶对数签名开始。** 三阶会增加许多含义难以说明的特征列，而模型通常无法有效利用如此多的列。
#
# **路径签名不能解决的问题。** 如果信号存在于水平值或总收益中，路径签名只会以更复杂的方式表示已有
# 数值；其各项也比移动平均更难解释。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本 Notebook 生成的特征
#
# | 特征列组 | 所含信息 | 是否因果 |
# |---|---|---|
# | `log-signature` 项 | 在窗口内部归一化后的路径形状 | 是 |
# | 第二层时间-价格项 | 路径相对其弦线偏离多远、持续多久 | 是 |
# | 第二层价格-成交量项 | 价格和成交量共同形成的环路方向 | 是 |
# | 跨资产第二层项 | 两个资产共同形成的环路方向 | 是 |
#
# 每项特征都由一个后向窗口计算，且每个坐标都相对于该窗口的首个观测值归一化，因此标记在某交易时段的
# 数值仅需该时段收盘时可用的信息即可计算。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **路径签名保留了汇总统计量丢弃的联合几何结构。** 第一层是各坐标的总变化，任何特征集都已包含；
#    第二层则是成对坐标之间的有符号面积，逐坐标计算的特征无法表达这项信息。
# 2. **时间坐标不可省略。** 若不包含时间，一段先涨后跌回到原点的窗口将无法与从未变动的窗口区分。
# 3. **使用对数形式。** 它以少得多的特征列保留同样的信息，因为完整签名的各项满足恒等关系，其中大部分
#    存在冗余。
# 4. **特征列数量随坐标维度呈指数增长。** 两个坐标、三阶签名的成本较低；五个坐标、三阶签名则每个
#    窗口会生成 156 列。
# 5. **单个标的的一次切分不足以排列两组特征。** 四个标的提供四组配对差异及其离散程度，足以描述哪组
#    特征更常带来改善，却不足以断言这种改善普遍成立。
#
# **已知局限。** 比较只使用一组参数固定的学习器，因此测得的是该学习器能提取多少信息，而不是特征实际
# 包含多少信息。四只来自同一资产类别的标的，每只仅做一次切分，样本数量少且彼此相关。由于窗口重叠，
# 拟合统计量和排序相关性均不满足显著性检验所需的独立性。此外，比较没有纳入成本、换手率或容量，因此
# 无法据此判断排序相关性的差异是否值得交易。
#
# **前一篇**：阅读 `04_kalman_filter` 和 `05_spectral_features`，了解本章另外两种序列汇总方法。
# **下一篇**：阅读 `07_arima_features`，了解如何对窗口拟合模型，而非对其进行变换。
