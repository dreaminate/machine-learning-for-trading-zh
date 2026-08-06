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
# # 用路径签名构造时间序列特征
#
# **Docker 镜像**：`ml4t-py312`
#
# > **需要 Docker**：本 notebook 使用仅支持 x86、且未包含在默认环境中的 `esig`。
# > 运行命令如下：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 09_model_based_features/06_path_signatures.py
# > ```
#
# 路径签名为提取时间序列中的顺序信息提供了一套数学框架。滞后特征会把历史压缩到
# 固定窗口内，而路径签名编码完整的路径动态，包括方向变化、反转和高阶模式。
#
# **学习目标**：
# - 理解路径签名如何从有序数据中提取特征
# - 使用 esig 库和时间增广计算路径签名
# - 通过深度截断和对数签名控制维度
# - 比较路径签名与传统滞后特征的预测能力
#
# **教材对应章节**：第 9 章第 9.2 节（信号变换与频谱特征）
#
# **前置内容**：`04_kalman_filter` 与 `05_spectral_features` 中介绍的其他信号
# 变换方法。

# %%
"""用路径签名构造时间序列特征：通过签名变换提取顺序信息。"""

import importlib
import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.metrics import pooled_ic
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score

from data import load_etfs
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
WINDOW_SIZE = 20
FORECAST_HORIZON = 5
SIGNATURE_DEPTH = 3
SEED = 42

# %%
set_global_seeds(SEED)

# %%
# `esig` 只包含在 py312 镜像中，且仅支持 x86；若运行环境不符，则明确报错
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
# ## 什么是路径签名？
#
# **路径签名**是概括连续路径形态的数学对象。对于 $d$ 维路径
# $X: [0,T] \rightarrow \mathbb{R}^d$，路径签名收集不超过给定深度的全部迭代积分：
#
# $$S(X)^{i_1, \ldots, i_k} = \int_{0 < t_1 < \cdots < t_k < T} dX_{t_1}^{i_1} \cdots dX_{t_k}^{i_k}$$
#
# 在**深度 1**，签名记录各坐标方向上的总位移，相当于净收益。在**深度 2**，签名中
# 出现交叉项：$S^{1,2}$ 刻画维度 1 与维度 2 之间扫过的“面积”，用于编码维度 1
# 先于还是滞后于维度 2 变化，即领先—滞后结构。深度越高，刻画的路径几何越细致。
#
# **用于特征工程时的重要性质**：
# - **重参数化不变性**：签名刻画的是发生了*什么*，而非发生的*速度*；同一价格轨迹
#   无论走得快慢，都会产生相同特征。
# - **普适性**：不同路径产生不同签名，即签名能够区分路径。
# - **可截断性**：完整签名是无限维的。实际应用通常在深度 $K$ 截断，一般取 2-4，
#   以保留信息量较高的项。
#
# 在金融场景中，价格先从 100 上涨至 110、再回落至 105 的路径，与先跌后涨并最终
# 收于 105 的路径具有不同签名。

# %% [markdown]
# ### 截断深度与特征解释
#
# 每增加一层截断深度，就会引入一层新的路径结构：
#
# | 深度 | 项数 | 含义 | 示例（价格与成交量路径） |
# |------|------|------|--------------------------|
# | 1 | $d$ | 总位移，即净变化 | 净收益、成交量净变化 |
# | 2 | $d + d^2$ | 两两交互，包括领先—滞后与面积 | 成交量领先还是滞后于价格变化？ |
# | 3 | $d + d^2 + d^3$ | 三阶交互 | 加速模式、反转序列 |
#
# **对数签名**是一种更紧凑的表示。对数签名位于自由 Lie 代数中，消除了完整签名中的
# 代数冗余。对于深度为 $K$ 的 $d$ 维路径，对数签名的维数为
# $\sum_{k=1}^{K} \frac{1}{k} \sum_{j|k} \mu(k/j) \, d^j$（Möbius 函数），
# 明显小于完整签名的 $\sum_{k=1}^{K} d^k$ 项。回归任务通常优先采用对数签名，
# 因为它更紧凑、冗余更少，同时保留相同的表达能力。

# %% [markdown]
# ### 时间增广
#
# 对金融数据而言，**时间增广路径**十分重要。如果不把时间作为显式坐标，从 100
# 上涨至 110 与从 100 下跌至 90 的路径只有符号不同；而先涨后跌并收于 100 的路径，
# 与先跌后涨并收于 100 的路径，会产生*完全相同*的深度 1 签名。加入单调递增的时间
# 坐标 $t \in [0, 1]$ 后，深度 2 的时间—价格交叉项能够区分上涨发生在窗口早期还是晚期。
#
# 增广路径写作 $(t, \text{price}_t, \text{volume}_t, \ldots)$。以一个先涨后跌的 ETF
# 5 日窗口为例，深度 1 签名只能反映净收益约为 0；深度 2 的时间—价格交叉项还能
# 判断峰值出现在窗口早期还是晚期，这是标准滞后特征无法表达的信息。价格—成交量的
# 深度 2 交叉项则可反映成交量领先还是滞后于价格反转。

# %% [markdown]
# ## 加载数据

# %%
# 加载 ETF 标的池；演示中仅保留主要指数 ETF
symbols = ["SPY", "QQQ", "IWM", "EFA"]
df = load_etfs(symbols=symbols)
df = df.sort(["symbol", "timestamp"])

# 检查日期范围
print(f"Assets: {df['symbol'].unique().to_list()}")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"Total rows: {len(df):,}")

# %% [markdown]
# ## 构造价格路径
#
# 计算签名前，需要将离散价格序列转换为路径。这里使用重叠窗口构造训练样本。

# %%
# WINDOW_SIZE、FORECAST_HORIZON 与 SIGNATURE_DEPTH 在参数单元中设置


def create_paths_and_targets(
    symbol_df: pl.DataFrame, window_size: int = 20, horizon: int = 5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    构造用于计算路径签名的重叠窗口。

    返回：
        paths：形状为 (n_windows, window_size, n_features) 的数组
        targets：未来收益率
        dates：各窗口的结束日期
    """
    # 计算收益率并标准化价格
    symbol_df = symbol_df.sort("timestamp")
    symbol_df = symbol_df.with_columns(
        ret=pl.col("close").pct_change(),
        log_ret=pl.col("close").log().diff(),
        norm_vol=(pl.col("volume") - pl.col("volume").mean()) / pl.col("volume").std(),
    ).drop_nulls()

    # 计算作为目标值的未来收益率
    symbol_df = symbol_df.with_columns(
        fwd_ret=pl.col("close").pct_change(horizon).shift(-horizon),
    )

    # 转换为 NumPy 数组，以便切分窗口
    timestamps = symbol_df["timestamp"].to_numpy()
    closes = symbol_df["close"].to_numpy()
    returns = symbol_df["ret"].to_numpy()
    fwd_returns = symbol_df["fwd_ret"].to_numpy()

    # 构造重叠窗口
    n = len(symbol_df)
    n_windows = n - window_size - horizon + 1

    if n_windows <= 0:
        return np.array([]), np.array([]), np.array([])

    # 每条路径包含时间、价格和收益率，构成信息更丰富的三维路径
    paths = []
    targets = []
    dates = []

    for i in range(n_windows):
        # 将时间标准化至 [0, 1]
        t = np.linspace(0, 1, window_size).reshape(-1, 1)

        # 在窗口内标准化价格，使起点为 0
        window_closes = closes[i : i + window_size]
        norm_price = (window_closes - window_closes[0]) / window_closes[0]
        norm_price = norm_price.reshape(-1, 1)

        # 累积收益率
        window_rets = returns[i : i + window_size]
        cum_ret = np.cumsum(window_rets).reshape(-1, 1)

        # 合并为路径：时间、价格、累积收益率
        path = np.hstack([t, norm_price, cum_ret])
        paths.append(path)

        # 目标值：窗口结束时点对应的未来收益率
        target_idx = i + window_size - 1
        targets.append(fwd_returns[target_idx])
        dates.append(timestamps[target_idx])

    paths = np.array(paths)
    targets = np.array(targets)
    dates = np.array(dates)

    # 移除目标值为 NaN 的样本
    valid_mask = ~np.isnan(targets)
    return paths[valid_mask], targets[valid_mask], dates[valid_mask]


# 为 SPY 构造路径
spy = df.filter(pl.col("symbol") == "SPY")
paths, targets, dates = create_paths_and_targets(spy, WINDOW_SIZE, FORECAST_HORIZON)
print(f"Created {len(paths)} paths of shape {paths.shape[1:]}")
print(f"Target stats: mean={targets.mean():.4f}, std={targets.std():.4f}")

# %% [markdown]
# ## 计算路径签名
#
# `esig` 可以高效计算路径签名。这里采用：
# - **深度 3**：捕捉路径分量之间最高三阶的交互
# - **对数签名**：减少冗余的紧凑表示


# %%
def compute_signatures(paths: np.ndarray, depth: int = 3) -> np.ndarray:
    """批量计算路径签名。"""
    n_paths = len(paths)
    signatures = []

    for i in range(n_paths):
        path = paths[i]
        # esig 要求路径为形状 (n_points, n_dims) 的二维数组
        sig = esig.stream2sig(path, depth)
        signatures.append(sig)

    return np.array(signatures)


# %%
def compute_logsignatures(paths: np.ndarray, depth: int = 3) -> np.ndarray:
    """批量计算更紧凑的对数签名。"""
    n_paths = len(paths)
    logsigs = []

    for i in range(n_paths):
        path = paths[i]
        logsig = esig.stream2logsig(path, depth)
        logsigs.append(logsig)

    return np.array(logsigs)


# 计算两种签名
signatures = compute_signatures(paths, SIGNATURE_DEPTH)
logsignatures = compute_logsignatures(paths, SIGNATURE_DEPTH)

print(f"Signature dimension (depth {SIGNATURE_DEPTH}): {signatures.shape[1]}")
print(f"Log-signature dimension (depth {SIGNATURE_DEPTH}): {logsignatures.shape[1]}")

# %% [markdown]
# ### 计算复杂度
#
# 签名维数随深度指数增长。对于在深度 $K$ 截断的 $d$ 维路径，完整签名包含
# $\sum_{k=1}^{K} d^k$ 项。本例由时间、价格和累积收益率构成的三维路径，在深度 3
# 产生 $3 + 9 + 27 = 39$ 个特征。五维路径（例如多资产路径）在深度 3 时，每个窗口
# 会产生 $5 + 25 + 125 = 155$ 个特征。
#
# 对数签名明显更紧凑：同一三维路径在深度 3 仅产生 14 个对数签名项，而完整签名有
# 39 项。因此，生产环境通常将对数签名作为默认选择。
#
# **实践建议**：多数日频应用截断至深度 2 已经足够。对于三阶交互（如加速模式）可能
# 含有信号的日内数据，深度 3 才可能提供额外价值。深度 4 及以上通常难以抵消特征数量
# 指数增长与过拟合风险。

# %% [markdown]
# ## 基准：传统滞后特征
#
# 为便于比较，从相同窗口构造标准技术特征。


# %%
def create_lag_features(paths: np.ndarray) -> np.ndarray:
    """
    从价格窗口中构造传统滞后特征。

    特征包括：
    - 窗口收益率
    - 波动率，即收益率标准差
    - 前半段与后半段的动量差异
    - 相对于窗口终点的最小值与最大值
    - 偏度代理指标
    """
    n_paths = len(paths)
    features = []

    for i in range(n_paths):
        path = paths[i]
        price = path[:, 1]  # 标准化价格列
        cum_ret = path[:, 2]  # 累积收益率列

        # 窗口总收益率
        total_ret = price[-1] - price[0]

        # 波动率，即增量的标准差
        increments = np.diff(price)
        vol = np.std(increments)

        # 动量：后半段相对于前半段
        mid = len(price) // 2
        first_half_ret = price[mid] - price[0]
        second_half_ret = price[-1] - price[mid]
        momentum = second_half_ret - first_half_ret

        # 回撤与上涨幅度
        max_price = np.max(price)
        min_price = np.min(price)
        max_relative = max_price - price[-1]
        min_relative = price[-1] - min_price

        # 偏度代理指标：均值减中位数
        skew_proxy = np.mean(price) - np.median(price)

        # 路径粗糙度：增量绝对值之和
        roughness = np.sum(np.abs(increments))

        feat = [
            total_ret,
            vol,
            momentum,
            max_relative,
            min_relative,
            skew_proxy,
            roughness,
        ]
        features.append(feat)

    return np.array(features)


lag_features = create_lag_features(paths)
print(f"Lag features dimension: {lag_features.shape[1]}")

# %% [markdown]
# ## 预测能力比较：路径签名与滞后特征
#
# 使用一个简单 GBM 作为统一测试框架，比较三组特征对未来 5 日收益率的预测能力。
# 这里评估的是**特征，而非模型构建**：所有特征使用同一学习器，以比较相对信息量。
# 模型选择与调参见第 12 章。
#
# 特征组如下：
# 1. 传统滞后特征
# 2. 路径签名
# 3. 组合特征，即路径签名加滞后特征

# %%
# 按时间顺序切分数据，避免前视偏差
train_size = int(0.7 * len(paths))
val_size = int(0.15 * len(paths))

X_lag_train = lag_features[:train_size]
X_lag_val = lag_features[train_size : train_size + val_size]
X_lag_test = lag_features[train_size + val_size :]

X_sig_train = logsignatures[:train_size]
X_sig_val = logsignatures[train_size : train_size + val_size]
X_sig_test = logsignatures[train_size + val_size :]

y_train = targets[:train_size]
y_val = targets[train_size : train_size + val_size]
y_test = targets[train_size + val_size :]

# 组合特征
X_comb_train = np.hstack([X_lag_train, X_sig_train])
X_comb_val = np.hstack([X_lag_val, X_sig_val])
X_comb_test = np.hstack([X_lag_test, X_sig_test])

print(f"Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")

# %%
# 训练模型
models = {}


def train_and_evaluate(X_train, X_val, X_test, y_train, y_val, y_test, name):
    """训练 GradientBoosting 模型并返回评估指标。"""
    model = GradientBoostingRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42
    )
    model.fit(X_train, y_train)

    train_r2 = r2_score(y_train, model.predict(X_train))
    val_r2 = r2_score(y_val, model.predict(X_val))
    test_r2 = r2_score(y_test, model.predict(X_test))

    # 信息系数，即秩相关系数
    test_pred = model.predict(X_test)
    ic = pooled_ic(y_test, test_pred)

    return {"train_r2": train_r2, "val_r2": val_r2, "test_r2": test_r2, "ic": ic, "model": model}


results = {
    "Lag Features": train_and_evaluate(
        X_lag_train, X_lag_val, X_lag_test, y_train, y_val, y_test, "Lag"
    ),
    "Log-Signatures": train_and_evaluate(
        X_sig_train, X_sig_val, X_sig_test, y_train, y_val, y_test, "Sig"
    ),
    "Combined": train_and_evaluate(
        X_comb_train, X_comb_val, X_comb_test, y_train, y_val, y_test, "Combined"
    ),
}

# %% [markdown]
# ## 结果比较

# %%
print("=" * 60)
print("Predictive Performance Comparison (5-day forward returns)")
print("=" * 60)
print(f"{'Feature Set':<20} {'Train R²':>10} {'Val R²':>10} {'Test R²':>10} {'Test IC':>10}")
print("-" * 60)
for name, res in results.items():
    print(
        f"{name:<20} {res['train_r2']:>10.4f} {res['val_r2']:>10.4f} {res['test_r2']:>10.4f} {res['ic']:>10.4f}"
    )
print("-" * 60)

# %% [markdown]
# **结果解释**：
#
# 各特征组的样本外 $R^2$ 均接近零（滞后特征为 $-0.010$，对数签名为 $-0.016$，
# 组合特征为 $+0.015$），这在日频收益率预测中较为常见。在本次单一切分评估中，
# 秩相关更具参考价值：组合特征的测试 IC 为 $0.136$，单独使用滞后特征和对数签名时
# 分别为 $0.093$ 与 $0.091$。因此，在该数据集上，两类特征具有互补性。本 notebook
# 未评估换手率、容量或交易成本，不能据此认定该 IC 差异具有可交易性。

# %% [markdown]
# ## 路径签名特征重要性可视化

# %%
# 组合模型的特征重要性
combined_model = results["Combined"]["model"]
n_lag = lag_features.shape[1]
n_sig = logsignatures.shape[1]

importances = combined_model.feature_importances_
lag_imp = importances[:n_lag].sum()
sig_imp = importances[n_lag:].sum()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# 按特征类别汇总重要性
ax = axes[0]
ax.bar(["Lag Features", "Signatures"], [lag_imp, sig_imp], color=["steelblue", "darkorange"])
ax.set_ylabel("Total Feature Importance")
ax.set_title("Feature Category Importance in Combined Model")

# 重要性最高的单项特征
ax = axes[1]
feature_names = [f"Lag_{i}" for i in range(n_lag)] + [f"Sig_{i}" for i in range(n_sig)]
top_k = 15
top_idx = np.argsort(importances)[-top_k:][::-1]
ax.barh(
    [feature_names[i] for i in top_idx],
    importances[top_idx],
    color=["steelblue" if i < n_lag else "darkorange" for i in top_idx],
)
ax.set_xlabel("Feature Importance")
ax.set_title(f"Top {top_k} Individual Features")
ax.invert_yaxis()

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 多资产路径签名分析
#
# 对多资产路径计算签名，可以刻画跨资产动态。


# %%
def create_multi_asset_paths(
    df: pl.DataFrame, symbols: list[str], window_size: int = 20
) -> tuple[np.ndarray, list]:
    """
    构造以多项资产收益率为不同维度的路径。
    """
    # 转换为宽表
    wide = df.pivot(on="symbol", index="timestamp", values="close").sort("timestamp").drop_nulls()

    # 计算收益率
    for sym in symbols:
        wide = wide.with_columns(
            ((pl.col(sym) - pl.col(sym).shift(1)) / pl.col(sym).shift(1)).alias(f"{sym}_ret")
        )

    wide = wide.drop_nulls()

    # 构造窗口
    n = len(wide)
    n_windows = n - window_size

    if n_windows <= 0:
        return np.array([]), []

    paths = []
    end_dates = []

    ret_cols = [f"{sym}_ret" for sym in symbols]

    for i in range(n_windows):
        window = wide[i : i + window_size]

        # 时间增广
        t = np.linspace(0, 1, window_size).reshape(-1, 1)

        # 各资产的累积收益率
        asset_paths = []
        for col in ret_cols:
            cum_ret = window[col].cum_sum().to_numpy().reshape(-1, 1)
            asset_paths.append(cum_ret)

        # 合并为：时间、资产 1 累积收益率、资产 2 累积收益率等
        path = np.hstack([t] + asset_paths)
        paths.append(path)
        end_dates.append(window["timestamp"][-1])

    return np.array(paths), end_dates


# 构造多资产路径
multi_paths, multi_dates = create_multi_asset_paths(df, symbols, WINDOW_SIZE)
if len(multi_paths) > 0:
    print(f"Multi-asset paths: {len(multi_paths)} windows, dimension {multi_paths.shape[2]}")

    # 计算签名
    multi_sigs = compute_logsignatures(multi_paths, depth=2)  # 维度较高，因此降低深度
    print(f"Multi-asset log-signature dimension: {multi_sigs.shape[1]}")
else:
    print("Insufficient data for multi-asset paths")

# %% [markdown]
# ## 路径签名的适用场景
#
# **当路径形态确实影响结果时，路径签名可能优于基础滞后特征**。典型场景包括日内微观
# 结构（执行时点、订单流模式）、期权到期动态（Gamma 对冲会形成独特的日内路径），
# 以及动量衰减模式（区分缓慢趋势与快速反转）。
#
# **对于以趋势跟踪为目标的股票日频数据，相比设计合理的滞后特征，路径签名的边际增益
# 往往有限。** 当简单特征的效果已接近上限，且执行时点依赖路径特征时，再测试路径签名。
#
# **路径签名更适合以下情况**：
# - 路径形态比具体取值更重要，例如模式识别
# - 特征需要对路径演化速度保持不变，即满足重参数化不变性
# - 路径分量之间的高阶交互含有信息
# - 为树模型、神经网络等机器学习模型构造特征
#
# **路径签名可能帮助不大的情况**：
# - 信号只存在于水平值或收益率中，例如简单动量
# - 计算预算非常有限，每个窗口的成本为 $O(n \times d^K)$
# - 高度重视可解释性，因为单个签名项较为抽象
#
# **多资产签名**用于刻画不同工具之间的领先—滞后动态，例如科技股动量（QQQ）是否
# 持续领先于广泛市场（SPY）。这一跨资产应用与第 9.6 节的面板特征相衔接。
#
# 在后向窗口内进行**滚动计算**可以维持因果性：时点 $t$ 只使用 $[t-W,t]$ 区间计算
# 签名。常用窗口长度为 5-60 日。
#
# **实践建议**：从深度 2 的对数签名开始。更高深度通常增益有限，且会提高过拟合风险。
# 对于多资产路径，将深度控制在 2，以限制特征数量。

# %% [markdown]
# ## 小结

# %%
summary = {
    "Data": "SPY ETF daily prices",
    "Window size": f"{WINDOW_SIZE} days",
    "Forecast horizon": f"{FORECAST_HORIZON} days",
    "Signature depth": SIGNATURE_DEPTH,
    "Signature dimension": signatures.shape[1],
    "Log-signature dimension": logsignatures.shape[1],
    "Lag features dimension": lag_features.shape[1],
    "Best IC (Test)": f"{max(r['ic'] for r in results.values()):.4f}",
    "Best model": max(results.keys(), key=lambda k: results[k]["ic"]),
}

print("\n=== Summary ===")
for key, value in summary.items():
    print(f"{key}: {value}")

# %% [markdown]
# ## 要点
#
# 1. **路径签名编码顺序结构**，能够补充传统特征遗漏的信息
# 2. **时间增广不可缺少**，否则部分先涨后跌与先跌后涨路径无法区分
# 3. **实际应用优先使用对数签名**，因为维度更低、冗余更少
# 4. **深度 2-3 通常足够**，更高深度会增加过拟合风险
# 5. **路径签名用于补充而非替代**传统特征
# 6. **跨资产签名**能够刻画领先—滞后关系与相关性动态
#
# **前序内容**：`04_kalman_filter` 介绍 Kalman 特征，`05_spectral_features` 介绍
# 频域特征。**下一步**：`07_arima_features` 介绍时域预测特征。第 12 章会在
# Gradient Boosting 模型中使用这些扩展特征。
