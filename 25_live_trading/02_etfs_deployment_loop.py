# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: py:percent,ipynb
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
# <a id="etfs-deployment-loop"></a>
#
# # ETF 部署循环
#
# **Docker 镜像**：`ml4t`
#
# **书中对应内容**：第 25 章第 25.7 节（运行就绪性）
#
# 本 Notebook 是本章端到端部署周期的核心演示。全书其他部分都基于截至 2025-12-31 的冻结数据进行训练、
# 评估和回测；本 Notebook 则是唯一会使用超出该截止日期数据的地方：实盘部署必须刷新输入数据、在扩展
# 历史数据上重新拟合模型、预测最新计划横截面，并暂存模拟经纪商订单。周期包含七个步骤：
#
# 1. **刷新**：通过 `ml4t-data` 的 `ETFDataManager.update()`，将 ETF K 线更新到最新可用日期。
# 2. **重新计算**：在扩展后的面板上计算金融特征。
# 3. **重新训练**：使用案例研究确定的正则化强度，在仅含金融特征的子集上重新拟合 Ridge 回归器。
# 4. **持久化**：将部署产物保存在 `25_live_trading/output/etfs_deployment/` 下。
# 5. **预测**：预测实盘窗口中的横截面。
# 6. **重放**：通过 `ml4t.backtest.Engine` 重放实盘窗口，生成离线参考信号带——也就是确定性历史重放
#    本应产生的交易记录。
# 7. **暂存**：为明确启用的 Alpaca 模拟交易会话暂存最新计划的 top-K 投资组合，随后将包含横截面、
#    离线信号带和逐代码执行状态的运行记录持久化为 JSON。
#
# **重要说明。** 本 Notebook 是部署工程演练，不构成投资建议。若已配置 Alpaca 模拟交易凭据、输入数据
# 已刷新到当前日期并明确启用提交选项，Notebook 可将计划投资组合路由到 Alpaca 模拟交易会话。默认执行
# 模式是基于参考信号带的离线空运行。
#
# **交叉引用**
# - 第 6 章：ETF 策略研究（案例设置）
# - 第 8 章：金融特征工程
# - 第 11 章：表格特征上的线性模型
# - 第 25.3 节：接入 Alpaca
# - 第 25.6 节：通过流水线验证确保技术一致性
# - 第 26 章：重复模型服务与监控
#
# **学习目标**
# - 在真实 ETF 数据上运行完整的重新训练和部署周期，不使用模拟组件。
# - 将部署产物与研究注册表运行记录分开持久化。
# - 为 Alpaca 股票模拟交易暂存投资组合，并将目标投资组合与 `ml4t.backtest.Engine` 生成的离线参考
#   信号带进行对账。
#
# **前置条件**
# - 已下载到 `ML4T_DATA_PATH/etfs/market` 的 ETF 数据。
# - 位于 `ML4T_DATA_PATH/macro` 的 FRED 宏观数据（用于收益率曲线状态特征）。
# - ETF 案例研究的前瞻收益标签 Parquet 文件和注册表，默认路径为
#   `case_studies/etfs/labels/fwd_ret_21d.parquet` 和 `case_studies/etfs/run_log/registry.db`。
# - Alpaca 模拟交易凭据 `ALPACA_API_KEY` / `ALPACA_SECRET_KEY`（可在 <https://app.alpaca.markets/paper>
#   免费获取）。

# %%
"""刷新数据、重新拟合、预测、暂存模拟组合，并持久化审计记录。"""

import json
import logging
import os
import pickle
import sqlite3
import warnings
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from _etfs_features import build_yield_curve, compute_financial_features, feature_columns
from async_utils import run_async
from ml4t.backtest import (
    BacktestConfig,
    DataFeed,
    Engine,
    ExecutionMode,
    OrderSide,
    OrderStatus,
    Strategy,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from data import load_etfs, load_macro
from utils.paths import display_path, get_case_study_dir, get_output_dir, registry_readonly_uri
from utils.style import COLORS, add_message_title, show_with_alt

# 如果已存在日志处理器，basicConfig 就不会执行任何操作；而导入特征库时会安装处理器，因此在此配置
# 根日志记录器会造成两个处理器同时存在，每行日志都会打印两次。应为本 Notebook 单独创建日志记录器
# 和处理器，而不要更改根日志记录器。
logger = logging.getLogger("etfs_deployment")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(_handler)
for _noisy in ("ml4t", "mlquant", "mlquant.features"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# %% tags=["parameters"]
EXPECTED_RIDGE_CONFIG = "ridge_a1000000.0"  # 设为 None 时报告注册表选项，而非要求其必须匹配
PRIMARY_LABEL = "fwd_ret_21d"
LIVE_WINDOW_START = "2025-01-01"  # 从此日期起的横截面会作为“实盘”预测
FORWARD_HORIZON_DAYS = 21  # fwd_ret_21d 标签周期（交易日）
TOP_K = 5
CASH_BUFFER = 0.02  # 账户中保留未分配资金的比例，确保下一根 K 线成交时资金充足
REBALANCE_EVERY_N_DAYS = 21  # 与标签周期一致
INITIAL_CASH = 100_000.0
COMMISSION_RATE = 0.0005
NOTIONAL_PER_LEG_USD = 5_000.0  # 实盘提交时每条订单腿的模拟名义金额
SUBMIT_PAPER_ORDERS = False  # 显式启用选项；默认执行离线空运行
REFRESH_DATA = False  # 为 True 时，调用 ml4t-data update 获取 2025-12-31 之后的 K 线

# %% [markdown]
# <a id="1-refresh-data"></a>
#
# ## 1. 刷新数据
#
# 部署循环的第一步是将本地 ETF 面板更新到最新。`ml4t.data.etfs.ETFDataManager.update()` 会读取现有
# Hive 分区 Parquet 文件，识别每个代码的最新日期，并只从 Yahoo 拉取缺失的尾部数据。本书附带的数据
# 截至 2025-12-31；本 Notebook 是唯一明确使用超出该截止日期数据的位置。
#
# 当 `REFRESH_DATA=False` 时会跳过此步骤并直接使用现有面板，使 Notebook 其余部分能够根据本书冻结
# 数据复现。

# %%
if REFRESH_DATA:
    from datetime import date

    from ml4t.data.etfs import ETFDataManager

    config_path = Path("data/etfs/market/config.yaml")
    manager = ETFDataManager.from_config(config_path)
    manager.config.storage_path = Path(os.environ["ML4T_DATA_PATH"]) / "etfs" / "market"
    manager.config.end = date.today().isoformat()
    update_stats = manager.update()
    manager._regenerate_combined()
    new_rows = sum(update_stats.values())
    print(
        f"ml4t-data update: {new_rows:,} new rows across {sum(1 for v in update_stats.values() if v)} symbols"
    )
else:
    print("Data refresh skipped (REFRESH_DATA=False); using existing 2025-12-31 panel")

# %% [markdown]
# <a id="2-load-inputs-and-compute-features"></a>
#
# ## 2. 加载输入并计算特征
#
# 仅使用金融特征的流水线位于 Notebook 旁边的 `_etfs_features.py` 中。它按顺序调用案例研究使用的相同
# `compute_*` 函数，去除模型型特征路径（HMM 状态、GARCH），并返回一个可直接用于训练的面板。模型型特征
# 会增加约 10 列，但每次重新训练都要为每个代码重新拟合 HMM 和 GARCH；部署时选择略微精简的特征集，
# 以换取在数秒而非数分钟内完成重新拟合。

# %%
prices = (
    load_etfs()
    .select(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    .sort(["symbol", "timestamp"])
)
print(
    f"Prices: {len(prices):,} rows x {prices['symbol'].n_unique()} symbols, "
    f"{prices['timestamp'].min()} to {prices['timestamp'].max()}"
)

yield_curve = build_yield_curve(load_macro())
print(f"Yield-curve frame: {len(yield_curve):,} rows")

# %%
features = compute_financial_features(prices, yield_curve)
fc = feature_columns(features)
print(f"Features: {features.shape}, {len(fc)} feature columns")

# %% [markdown]
# <a id="3-build-training-matrix-and-refit"></a>
#
# ## 3. 构建训练矩阵并重新拟合
#
# 训练时会根据 `(timestamp, symbol)` 将特征与案例研究的 `fwd_ret_21d` 标签 Parquet 文件连接。标签
# 周期为 21 个交易日，因此训练集中的最新行位于最近特征行之前 21 天。实盘窗口内的数据有特征但没有
# 标签，只用于预测。
#
# 部署拟合是对完整扩展面板进行**单次 Ridge 回归**——不执行滚动窗口交叉验证、不逐折缩放，也不搜索
# 超参数。正则化强度来自案例研究，而非在此处重新搜索；这使*研究产物*（保存在注册表中、经过交叉验证、
# 报告 IC）与*部署产物*（单次拟合、使用完整历史、通过治理流程）彼此分离。
#
# <a id="where-the-regularisation-strength-comes-from"></a>
#
# ### 正则化强度的来源
#
# 若在参数单元中以字面值写入借用的超参数，就会成为无人检查的数值：注册表的领先配置可能会在下一次
# 搜索中变化，而此处不会察觉。下方单元会查询注册表，找出此标签在验证 IC 上排名最高的 Ridge 配置，
# 从该运行已解析的参数中读取 alpha，并与 `EXPECTED_RIDGE_CONFIG` 核对。将该固定值设为 `None` 时，
# 会报告注册表当前选择，而不强制断言；如果有意重新搜索案例研究，应采用这种设置。
#
# 固定值标识的是**配置**，而不是训练哈希。重新拟合时，即使选择了相同配置，哈希也会改变，因此若固定
# 哈希，在配置未变的运行中也会触发。
#
# `registry_readonly_uri` 会以 `mode=ro` 打开注册表，并仅在确有必要时添加 `immutable=1`。实时注册表
# 是一个由参数搜索并发写入的 WAL 数据库；不可变连接会忽略 -wal 文件并读取 WAL 之前的主文件，因此此处
# 可能读到过时的领先配置，或显示某张表似乎不存在。另一种情况是下载的产物包，其目录树不可写；此时该
# 标志可以让 WAL 读取器打开文件。

# %%
etfs_dir = get_case_study_dir("etfs")
labels_path = etfs_dir / "labels" / f"{PRIMARY_LABEL}.parquet"
registry_path = etfs_dir / "run_log" / "registry.db"
registry_uri = registry_readonly_uri(registry_path)
with sqlite3.connect(registry_uri, uri=True) as conn:
    winner = conn.execute(
        """SELECT tr.config_name, tr.spec_json, pm.ic_mean
           FROM training_runs tr
           JOIN prediction_sets ps ON ps.training_hash = tr.training_hash
           JOIN prediction_metrics pm ON pm.prediction_hash = ps.prediction_hash
           WHERE tr.family = 'linear'
             AND tr.label = ?
             AND tr.config_name LIKE 'ridge_%'
             AND ps.split = 'validation'
           ORDER BY pm.ic_mean DESC
           LIMIT 1""",
        (PRIMARY_LABEL,),
    ).fetchone()
if winner is None:
    raise RuntimeError(
        f"The ETFs registry holds no validated Ridge run for {PRIMARY_LABEL}; "
        "the case study's linear stage has to run before this notebook can borrow from it."
    )
SOURCE_CONFIG, source_spec_json, source_ic = winner
source_spec = json.loads(source_spec_json)

# 每个参数搜索配置的所有折都使用同一个 alpha 拟合；若该集合含有多个值，就意味着配置名无法再标识
# 唯一的正则化强度。
fold_alphas = {
    params["alpha"]
    for params in source_spec["computation"]["model"]["effective_params_by_fold"].values()
}
if len(fold_alphas) != 1:
    raise RuntimeError(f"{SOURCE_CONFIG} was fitted at more than one alpha: {sorted(fold_alphas)}")
RIDGE_ALPHA = float(fold_alphas.pop())

# 源运行读取的产物决定了其特征集；"label" 是目标变量，不是特征族。
SOURCE_FEATURE_SETS = sorted(set(source_spec["computation"]["feature_artifacts"]) - {"label"})

# `_etfs_features.compute_financial_features` 会精确构建金融特征族，因此此处记录的是上方实际拟合的
# 内容，而非重申计划。
DEPLOYED_FEATURE_SETS = ["financial"]

assert EXPECTED_RIDGE_CONFIG in (None, SOURCE_CONFIG), (
    f"The registry now leads with {SOURCE_CONFIG}, not {EXPECTED_RIDGE_CONFIG}. "
    "Re-pin deliberately rather than following the leader silently."
)
print(f"Registry leader on validation IC: {SOURCE_CONFIG}  (IC {source_ic:.4f})")
print(f"  alpha:        {RIDGE_ALPHA:g}")
print(f"  tuned on:     {SOURCE_FEATURE_SETS}")
print(f"  deployed on:  {DEPLOYED_FEATURE_SETS}")
dropped_feature_sets = sorted(set(SOURCE_FEATURE_SETS) - set(DEPLOYED_FEATURE_SETS))
print(f"  dropped here: {dropped_feature_sets or 'none'}")

# %% [markdown]
# 运行时列出的被舍弃特征就是迁移成本。本 Notebook 只拟合金融特征族，因为部署不愿意在每次数据更新时
# 为每个代码重新拟合 HMM 和 GARCH；而继承的配置是根据注册表记录的特征族调优的。针对一种特征集选出的
# alpha 不适用于另一种特征集，因此只要下方列出有被舍弃的特征，该数值就只是从研究阶段沿用的起点，
# 并非针对此处实际拟合模型调出的值。本 Notebook 不会重新推导 alpha；若部署需要重新推导，就应基于
# 自身特征集执行搜索。

# %%
labels = pl.read_parquet(labels_path)
panel = features.join(labels, on=["timestamp", "symbol"], how="inner")
print(f"Joined panel: {len(panel):,} rows over {panel['symbol'].n_unique()} symbols")

# %% [markdown]
# <a id="lookahead-guard"></a>
#
# ### 前瞻信息防护
#
# 时间戳 `t` 对应的 `fwd_ret_21d` 标签会读取 `t + 21 trading days` 的未来价格。若训练集截至
# `t = LIVE_WINDOW_START - 1 day`，训练期最后 21 个交易日的标签就会使用实盘窗口内的价格计算，
# 而这些正是我们即将进行预测时所针对的价格。为使训练严格早于实盘窗口，训练掩码截至
# `LABEL_AVAILABLE_AS_OF`——即其前瞻周期标签在 `LIVE_WINDOW_START` 前完成的最后一个交易日。

# %%
trading_days = panel.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()
live_start_date = pl.Series([LIVE_WINDOW_START]).str.to_date()[0]
days_before_live = [d for d in trading_days if d < live_start_date]
if len(days_before_live) <= FORWARD_HORIZON_DAYS:
    raise ValueError(
        f"Panel has only {len(days_before_live)} trading days before LIVE_WINDOW_START "
        f"({LIVE_WINDOW_START}); cannot guarantee {FORWARD_HORIZON_DAYS}-day horizon margin."
    )
LABEL_AVAILABLE_AS_OF = days_before_live[-FORWARD_HORIZON_DAYS - 1]
FEATURE_CUTOFF_DATE = days_before_live[-1]
print(
    f"Feature cutoff:        {FEATURE_CUTOFF_DATE}\n"
    f"Label available as of: {LABEL_AVAILABLE_AS_OF}  "
    f"({FORWARD_HORIZON_DAYS} trading days before {LIVE_WINDOW_START})"
)

# %%
train_mask = pl.col("timestamp") <= pl.lit(LABEL_AVAILABLE_AS_OF)
training = panel.filter(train_mask).drop_nulls(subset=[PRIMARY_LABEL])
assert training["timestamp"].max() <= LABEL_AVAILABLE_AS_OF
X_train = training.select(fc).to_numpy()
y_train = training[PRIMARY_LABEL].to_numpy()

imputer = SimpleImputer(strategy="median").fit(X_train)
scaler = StandardScaler().fit(imputer.transform(X_train))
model = Ridge(alpha=RIDGE_ALPHA).fit(scaler.transform(imputer.transform(X_train)), y_train)

print(f"Training rows: {len(X_train):,} | features: {len(fc)} | α = {RIDGE_ALPHA:g}")
print(f"Coefficient L2 norm: {np.linalg.norm(model.coef_):.4f}  intercept: {model.intercept_:.6f}")

# %% [markdown]
# <a id="4-persist-the-deployment-artefact"></a>
#
# ## 4. 持久化部署产物
#
# 产物会写入本章目录下的路径，避免混入案例研究注册表。每次运行都会记录所用数据范围、训练时间戳、来源
# 案例研究配置和特征列顺序。列顺序属于接口契约的一部分，因为预测步骤依赖按列位置对齐。

# %%
ARTIFACT_DIR = get_output_dir(25, "etfs_deployment")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR = ARTIFACT_DIR / "runs"
RUNS_DIR.mkdir(exist_ok=True)

with open(ARTIFACT_DIR / "model.pkl", "wb") as f:
    pickle.dump(model, f)
with open(ARTIFACT_DIR / "imputer.pkl", "wb") as f:
    pickle.dump(imputer, f)
with open(ARTIFACT_DIR / "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open(ARTIFACT_DIR / "feature_columns.json", "w") as f:
    json.dump(fc, f, indent=2)

training_metadata = {
    "trained_at": datetime.now(UTC).isoformat(),
    "data_range": {
        "start": str(training["timestamp"].min()),
        "end": str(training["timestamp"].max()),
    },
    "feature_cutoff_date": str(FEATURE_CUTOFF_DATE),
    "label_available_as_of": str(LABEL_AVAILABLE_AS_OF),
    "forward_horizon_days": FORWARD_HORIZON_DAYS,
    "live_window_start": LIVE_WINDOW_START,
    "n_train_rows": int(len(X_train)),
    "n_features": len(fc),
    "label": PRIMARY_LABEL,
    "model_class": "sklearn.linear_model.Ridge",
    "ridge_alpha": RIDGE_ALPHA,
    "source_case_study": "etfs",
    "source_config_name": SOURCE_CONFIG,
    "source_config_feature_sets": SOURCE_FEATURE_SETS,  # 调优 alpha 时使用的特征集合
    "deployed_feature_sets": DEPLOYED_FEATURE_SETS,  # 此次拟合实际使用的特征集合
    "intercept": float(model.intercept_),
    "coef_l2_norm": float(np.linalg.norm(model.coef_)),
}
with open(ARTIFACT_DIR / "training_metadata.json", "w") as f:
    json.dump(training_metadata, f, indent=2)

print(f"Artefact written to {display_path(ARTIFACT_DIR)}")

# %% [markdown]
# <a id="5-predict-the-live-window"></a>
#
# ## 5. 预测实盘窗口
#
# 预测覆盖从 `LIVE_WINDOW_START` 起的每个横截面。特征全为空的行会被丢弃，其余空值由持久化的填补器
# 处理。同一份预测带会供两个下游路径使用：离线 `Engine` 重放（§7）和暂存 Alpaca 模拟交易订单（§8）。
# 因此，若两者行为不同，原因应追溯到成交时序或经纪商端细节，而非模型输出。

# %%
live_mask = pl.col("timestamp") >= pl.lit(LIVE_WINDOW_START).str.to_date()
# 只丢弃整行特征都为空（没有信号）的数据行；只有少数预热期特征不完整的行仍会送入持久化
# SimpleImputer（以中位数填补），与上方训练流水线保持一致。
live_panel = features.filter(live_mask).select(["timestamp", "symbol", *fc])
live_panel = live_panel.filter(~pl.all_horizontal([pl.col(c).is_null() for c in fc]))
X_live = live_panel.select(fc).to_numpy()
preds = model.predict(scaler.transform(imputer.transform(X_live)))
predictions = live_panel.select(["timestamp", "symbol"]).with_columns(pl.Series("score", preds))
# 实盘窗口必须覆盖特征面板的末尾：若预测带提前结束，部署就会静默地对过时横截面评分。若拿
# `predictions` 自身作比较，就等于将数据框与自身列的副本比较，不可能检测出问题。
assert predictions["timestamp"].max() == features["timestamp"].max(), (
    f"Predictions stop at {predictions['timestamp'].max()} but features run to "
    f"{features['timestamp'].max()}; the newest cross-section carries no score."
)
print(
    f"Predictions over live window: {len(predictions):,} rows on {predictions['timestamp'].n_unique()} dates"
)

# %% [markdown]
# <a id="6-build-the-cross-sectional-strategy"></a>
#
# ## 6. 构建横截面策略
#
# 部署策略会对预测值排名前 `TOP_K` 的 ETF 等权持有，每隔 `REBALANCE_EVERY_N_DAYS` 个交易日再平衡。
# `on_data` 接口与本章其他策略完全相同：接收 K 线字典，查找当前时间戳对应的预测表，计算目标权重，
# 并发送订单。
#
# 仓位会按经纪商当前账户价值计算，而非使用 `INITIAL_CASH`，这样盈亏累积时杠杆保持不变；同时会留出
# 少量现金。设置 `CASH_BUFFER` 是因为订单按当前 K 线收盘价确定规模，却在下一根 K 线上成交：若隔夜
# 价格朝不利方向波动并加上手续费，按完整账户价值建仓的组合就可能超出可用资金。经纪商会拒绝最后一条
# 订单腿，而非自动缩小成交数量。2% 是根据当前窗口设定的余量，不构成保证——若组合隔夜跳空上涨约 2%，
# 资金仍可能不足。下方状态检查会将此情况转为明确停止，而不是悄悄形成空头组合。


# %%
# compliance: skip cell_size - 一个 Strategy 连接预测、经纪商和信号日志
class CrossSectionalRidgeStrategy(Strategy):
    """根据持久化的 Ridge 预测构建 Top-K 等权组合。"""

    def __init__(
        self,
        predictions: pl.DataFrame,
        top_k: int,
        rebalance_every: int,
        symbols: list[str],
        cash_buffer: float,
    ):
        self.predictions = predictions
        self.top_k = top_k
        self.rebalance_every = rebalance_every
        self.symbols = symbols
        self.cash_buffer = cash_buffer
        self._bars_seen = 0
        self.signal_log: list[dict] = []
        self.rebalance_log: list[dict] = []

    def on_start(self, broker):
        self._bars_seen = 0
        self.signal_log = []
        self.rebalance_log = []

    def on_data(self, timestamp, data, context, broker):
        self._bars_seen += 1
        if (self._bars_seen - 1) % self.rebalance_every != 0:
            return

        ts = timestamp.date() if hasattr(timestamp, "date") else timestamp
        ts = pl.lit(ts).cast(pl.Date)
        scores = self.predictions.filter(pl.col("timestamp") == ts).sort("score", descending=True)
        if len(scores) == 0:
            return

        targets = scores.head(self.top_k)["symbol"].to_list()
        target_set = set(targets)
        self.rebalance_log.append({"timestamp": timestamp, "targets": targets})
        prices = {s: data[s]["close"] for s in self.symbols if s in data}

        account_value = broker.get_account_value() * (1.0 - self.cash_buffer)

        for symbol in self.symbols:
            position = broker.get_position(symbol)
            qty = float(position.quantity) if position is not None else 0.0

            if symbol in target_set:
                # 持仓代码在此周期没有 K 线时，应在缺口期间继续持有，而不是将数据缺失视为退出信号。
                if symbol not in prices:
                    continue
                weight = 1.0 / self.top_k
                cash_value = account_value * weight
                target_qty = round(cash_value / prices[symbol])
            else:
                target_qty = 0.0

            delta = target_qty - qty
            if abs(delta) < 1:
                continue

            side = OrderSide.BUY if delta > 0 else OrderSide.SELL
            broker.submit_order(symbol, abs(int(delta)), side=side)
            self.signal_log.append(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "side": side.value,
                    "delta": int(delta),
                    "target_qty": int(target_qty),
                    "score": float(scores.filter(pl.col("symbol") == symbol)["score"][0])
                    if symbol in target_set
                    else None,
                }
            )

    def on_end(self, broker):
        pass


# %% [markdown]
# <a id="7-offline-reference-tape-through-ml4tbacktestengine"></a>
#
# ## 7. 通过 `ml4t.backtest.Engine` 生成离线参考信号带
#
# 使用 `NEXT_BAR` 执行方式，通过 `ml4t.backtest.Engine` 重放实盘窗口，生成离线参考信号带：如果部署循环
# 从 `LIVE_WINDOW_START` 起每天运行至最新可用日期，期间会进行的每次再平衡都会记录在其中。§9 对账时会
# 将此信号带作为确定性反事实基准。要回答的问题不是“实盘经纪商是否以与回测相同的价格成交”（实盘成交
# 使用市场价格，本就无法保证相同），而是“在最近一次再平衡日，实盘经纪商是否收到了与离线重放相同的
# 投资组合”。

# %%
live_prices = prices.filter(pl.col("timestamp") >= pl.lit(LIVE_WINDOW_START).str.to_date())
backtest_input = live_prices
ALL_SYMBOLS = sorted(predictions["symbol"].unique().to_list())

feed_backtest = DataFeed(prices_df=backtest_input)
strategy_backtest = CrossSectionalRidgeStrategy(
    predictions=predictions,
    top_k=TOP_K,
    rebalance_every=REBALANCE_EVERY_N_DAYS,
    symbols=ALL_SYMBOLS,
    cash_buffer=CASH_BUFFER,
)
engine_backtest = Engine(
    feed=feed_backtest,
    strategy=strategy_backtest,
    config=BacktestConfig(
        initial_cash=INITIAL_CASH,
        execution_mode=ExecutionMode.NEXT_BAR,
        commission_rate=COMMISSION_RATE,
    ),
)
backtest_results = engine_backtest.run()
assert strategy_backtest.rebalance_log, "Offline replay produced no scheduled rebalances"
print(f"Backtest final value: ${backtest_results['final_value']:,.2f}")
print(f"Backtest total return: {backtest_results['total_return_pct']:.2f}%")
print(f"Backtest signals: {len(strategy_backtest.signal_log)}")

# %% [markdown]
# 下方会将重放结果视为部署原本会执行的确定性记录，因此若经纪商拒绝了策略发出的订单，就不能再如此
# 解读。这里使用与实盘提交相同的四类状态：策略日志中的信号属于目标订单，只有已成交订单才算接受。设置
# `CASH_BUFFER` 之前，本窗口中所有订单腿均按完整账户价值计算，导致八次拒绝，而 Notebook 中没有任何
# 检查发现这一问题。
#
# 最后一根 K 线上仍处于待处理状态的订单属于另一种情况，会单独计数。在 `NEXT_BAR` 模式下，引擎会在
# 下一根 K 线开始时成交订单；而最后一根 K 线后面没有下一根 K 线，因此若窗口最后一天触发再平衡，整个
# 组合都会处于未成交状态。这是重放数据带已经结束，并非经纪商拒绝订单。

# %%
last_bar_ts = engine_backtest.equity_curve[-1][0]
refused, pending_at_end = [], []
for order in engine_backtest.broker.orders:
    if order.status is OrderStatus.FILLED:
        continue
    if order.status is OrderStatus.PENDING and order.created_at == last_bar_ts:
        pending_at_end.append(order)
    else:
        refused.append(order)

print(f"Offline orders: {len(engine_backtest.broker.orders)}")
print(f"  filled:              {len(engine_backtest.broker.fills)}")
print(f"  unfilled at the end: {len(pending_at_end)}")
print(f"  refused:             {len(refused)}")
for order in refused[:5]:
    print(f"    {order.asset} {order.side.value} {order.quantity:g}: {order.rejection_reason}")
assert not refused, (
    f"The offline replay did not place the basket it logged: {len(refused)} order(s) refused. "
    "A refused order means the reference tape and the strategy's own signal log disagree, "
    "so the reconciliation below would compare an intended basket against one never held."
)

# %% [markdown]
# <a id="what-the-replay-looks-like-over-the-window"></a>
#
# ### 整个窗口内的重放结果
#
# 上方的年度收益只有一个数值，却掩盖了部署审查首先需要了解的两个问题：策略的盈利是持续产生的，还是
# 集中在某一时段；以及期间最大回撤有多深。单张图可以同时回答这两个问题，而汇总数据无法展示。
#
# 这是离线参考信号带，不是实盘结果。它表示对实盘窗口进行确定性重放时会产生什么，用于与下方实际暂存的
# 投资组合对账。

# %%
equity_dates = [ts for ts, _ in engine_backtest.equity_curve]
equity_values = np.asarray([value for _, value in engine_backtest.equity_curve], dtype=float)
drawdown = equity_values / np.maximum.accumulate(equity_values) - 1.0

fig, axes = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1])
axes[0].plot(equity_dates, equity_values, color=COLORS["blue"], linewidth=1.4)
axes[0].axhline(INITIAL_CASH, color=COLORS["neutral"], linestyle="--", linewidth=1)
axes[0].set_ylabel("Account value (USD)")
axes[1].fill_between(equity_dates, drawdown * 100, 0, color=COLORS["negative"], alpha=0.35)
axes[1].set_ylabel("Drawdown (%)")
axes[1].set_xlabel("Date")
add_message_title(
    axes[0],
    "Account value and drawdown over the live window",
    subtitle="Deterministic replay through the backtest engine, not a live result",
)
show_with_alt(
    fig,
    "Two panels sharing a date axis over the live window. The upper panel traces account value "
    "against a dashed line at the starting balance, "
    + ("ending above it" if backtest_results["final_value"] >= INITIAL_CASH else "ending below it")
    + ". The lower panel shades the drawdown from the running peak, which returns to zero at each "
    "new high; its deepest point falls in "
    f"{equity_dates[int(np.argmin(drawdown))]:%B %Y}.",
)

# %% [markdown]
# <a id="8-live-submission-through-alpaca-paper-equities"></a>
#
# ## 8. 通过 Alpaca 股票模拟交易提交订单
#
# 执行阶段会为 Alpaca 股票模拟交易暂存**最近一次计划再平衡**的投资组合。§7 中的离线信号带已经展示
# 了整个实盘窗口内部署会执行的操作；本步骤回答一个范围更小、更明确的问题：*计划投资组合是否与考虑
# 调度时间的离线参考一致？*
#
# 只有三项控制条件同时满足，才会开启经纪商会话：数据已刷新、已明确启用订单提交、已配置 Alpaca 模拟交易
# 凭据。默认路径是离线空运行，绝不会连接经纪商。

# %%
ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY")
HAS_ALPACA = bool(ALPACA_API_KEY and ALPACA_SECRET_KEY)
latest_prediction_ts = predictions["timestamp"].max()

# 策略的再平衡日志是调度对齐的权威依据，也包括因持仓未变而没有生成订单的再平衡记录。
latest_rebalance = strategy_backtest.rebalance_log[-1]
deployment_ts = latest_rebalance["timestamp"]
deployment_ts = deployment_ts.date() if hasattr(deployment_ts, "date") else deployment_ts
SUBMISSION_ELIGIBLE = bool(
    HAS_ALPACA and SUBMIT_PAPER_ORDERS and REFRESH_DATA and deployment_ts == latest_prediction_ts
)

if SUBMISSION_ELIGIBLE:
    from ml4t.live.brokers.alpaca import AlpacaBroker

    broker = AlpacaBroker(
        api_key=ALPACA_API_KEY,
        secret_key=ALPACA_SECRET_KEY,
        paper=True,
    )
    print("Alpaca paper execution armed for the current scheduled rebalance.")
else:
    broker = None
    print("Execution plane is an offline dry run; no broker connection will be opened.")


# 选择最近一次计划再平衡对应的横截面，而非两次再平衡之间任意一天的数据。
latest_ts = deployment_ts
latest_cross_section = (
    predictions.filter(pl.col("timestamp") == latest_ts).sort("score", descending=True).head(TOP_K)
)
latest_prices = live_prices.filter(pl.col("timestamp") == latest_ts).select(["symbol", "close"])
basket = latest_cross_section.join(latest_prices, on="symbol", how="left")
print(f"Latest scheduled cross-section: {latest_ts}")
print(f"Top-{TOP_K} basket:")

# %%
basket

# %% [markdown]
# <a id="submission-routine"></a>
#
# ### 提交流程
#
# `submit_basket` 遍历最近一次计划再平衡的 top-K 横截面，根据 `NOTIONAL_PER_LEG_USD` 计算股数，并将每条
# 订单腿作为异步市价单发送。每条订单腿的状态有四种：`submitted`（经纪商已接受）、`submit_failed`
#（经纪商拒绝，详情记录在 `error` 中）、`no_ref_price`（缺少参考价格）和 `dry_run`。下游会根据这些
# 状态计算四类结果（`intended / attempted / accepted / failed`），使运行记录的组合处置粒度符合第 26 章
# 监控层的预期。


# %%
# compliance: skip cell_size - 一个异步循环负责经纪商订单提交和逐腿状态记录
async def submit_basket(rows: list[dict]) -> list[dict]:
    if broker is not None:
        await broker.connect()
    results = []
    try:
        for row in rows:
            sym = row["symbol"]
            ref_price = float(row["close"]) if row.get("close") is not None else 0.0
            record = {
                "symbol": sym,
                "predicted_return": row["score"],
                "ref_price": ref_price,
            }
            if not SUBMISSION_ELIGIBLE:
                record["status"] = "dry_run"
                results.append(record)
                continue
            if ref_price <= 0:
                record["status"] = "no_ref_price"
                results.append(record)
                continue
            qty = max(int(NOTIONAL_PER_LEG_USD // ref_price), 1)
            try:
                order = await broker.submit_order_async(
                    asset=sym,
                    quantity=qty,
                    side=OrderSide.BUY,
                )
                record["status"] = "submitted"
                record["qty"] = qty
                # 在某些经纪商客户端状态中，``order.id`` 为 0 是合法值；使用 ``or`` 会错误回退到
                # ``str(order)``。
                oid = getattr(order, "id", None)
                record["order_id"] = oid if oid is not None else str(order)
            except Exception as exc:
                record["status"] = "submit_failed"
                record["error"] = repr(exc)[:200]
                logger.warning("Alpaca submit failed for %s: %s", sym, exc)
            results.append(record)
    finally:
        if broker is not None:
            await broker.disconnect()
    return results


exec_results = run_async(submit_basket(basket.to_dicts()))

# %% [markdown]
# <a id="four-buckets-not-one-status"></a>
#
# ### 四类状态，而非单一状态
#
# 投资组合中的每条订单腿最终会处于四种状态之一；将它们合并会丢失值得监控的信息。**目标订单**是策略
# 选中的所有代码。**已尝试**是实际发送到经纪商的子集，不包括空运行和缺少参考价格的订单腿。**已接受**
# 是经纪商已确认的订单，**失败**是经纪商拒绝的订单。
#
# 目标订单与已接受订单之间的差异，正是部署悄悄偏离研究结果的地方。若某次运行计划交易五只股票，却只有
# 三只被接受，那么实际执行策略与目标策略相差两只股票，而权益曲线不会显示这一点。

# %%
SUBMIT_ATTEMPTED_STATUSES = {"submitted", "submit_failed"}
intended_basket = sorted(r["symbol"] for r in exec_results)
attempted_basket = sorted(
    r["symbol"] for r in exec_results if r["status"] in SUBMIT_ATTEMPTED_STATUSES
)
accepted_basket = sorted(r["symbol"] for r in exec_results if r["status"] == "submitted")
failed_basket = sorted(r["symbol"] for r in exec_results if r["status"] == "submit_failed")

status_counts: dict[str, int] = {}
for r in exec_results:
    status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
print("Execution summary:", dict(sorted(status_counts.items())))
print(
    f"intended={len(intended_basket)} / attempted={len(attempted_basket)} / "
    f"accepted={len(accepted_basket)} / failed={len(failed_basket)}"
)

# %%
exec_summary = pl.DataFrame(
    [
        {
            "symbol": r["symbol"],
            "predicted_return": round(r["predicted_return"], 6),
            "status": r["status"],
            "qty": r.get("qty"),
            "order_id": (str(r["order_id"])[:20] if "order_id" in r else None),
            "error": (r["error"][:60] if "error" in r else None),
        }
        for r in exec_results
    ]
)
exec_summary

# %% [markdown]
# <a id="9-reconcile-live-basket-against-offline-reference"></a>
#
# ## 9. 将实盘组合与离线参考对账
#
# §7 的离线参考信号带，是使用 `NEXT_BAR` 历史重放时，部署在整个实盘窗口内会进行的所有再平衡的确定性
# 记录。§8 中的实盘提交会根据最近一次计划横截面（`latest_ts`）构建新的 top-K 组合。下方对账会在同一
# 日期比较该目标组合和策略记录的目标组合。
#
# 调度对齐很重要：将计划中的离线再平衡与任意日期的横截面相比，不算一致性测试。策略再平衡日志记录了
# 每个目标组合，包括持仓不变、未产生订单的组合。

# %% [markdown]
# <a id="flattening-the-offline-tape"></a>
#
# ### 展平离线信号带
#
# 策略信号日志是包含时间戳对象的字典列表。下方对账按日期比较投资组合，因此会将日志展平为日期、代码、
# 方向和股数变化，并将时间戳转换为日期字符串。排序后即可比较在相同窗口内的两次运行，不依赖引擎偶然
# 产生信号的先后顺序。


# %%
def _normalise(records: list[dict]) -> list[tuple]:
    out = []
    for r in records:
        ts = r["timestamp"]
        ts_key = ts.date().isoformat() if hasattr(ts, "date") else str(ts)[:10]
        out.append((ts_key, r["symbol"], r["side"], int(r["delta"])))
    return sorted(out)


# %%
offline_tape = _normalise(strategy_backtest.signal_log)
print(f"Offline reference tape: {len(offline_tape)} signals over the live window")

latest_ts_key = latest_ts.date().isoformat() if hasattr(latest_ts, "date") else str(latest_ts)[:10]
live_basket_symbols = intended_basket
last_offline_date = latest_ts_key
last_offline_basket = sorted(latest_rebalance["targets"])
shared = sorted(set(last_offline_basket) & set(live_basket_symbols))
only_offline = sorted(set(last_offline_basket) - set(live_basket_symbols))
only_live = sorted(set(live_basket_symbols) - set(last_offline_basket))
basket_overlap = len(shared) / max(len(last_offline_basket), len(live_basket_symbols), 1)
print(f"Reconciliation date: {latest_ts_key} (scheduled rebalance)")
print(f"Offline target basket: {last_offline_basket}")
print(f"Staged paper basket:   {live_basket_symbols}")
print(
    f"Symbol overlap: {len(shared)}/"
    f"{max(len(last_offline_basket), len(live_basket_symbols))} "
    f"({basket_overlap:.0%})"
)
assert not only_offline and not only_live, (
    f"Basket mismatch: only_offline={only_offline}, only_staged={only_live}"
)

# %% [markdown]
# <a id="10-persist-run-metadata"></a>
#
# ## 10. 持久化运行元数据
#
# 部署循环的最后一步是写入运行记录。每条记录都会捕获第 26 章监控层进行持续部署分析所需的信息：数据
# 范围、产物路径、最新横截面、离线参考信号带和实盘执行状态。

# %%
run_record = {
    "run_started_at": datetime.now(UTC).isoformat(),
    "live_window": {"start": LIVE_WINDOW_START},
    "data_range": training_metadata["data_range"],
    "feature_cutoff_date": str(FEATURE_CUTOFF_DATE),
    "label_available_as_of": str(LABEL_AVAILABLE_AS_OF),
    "forward_horizon_days": FORWARD_HORIZON_DAYS,
    "artefact_dir": display_path(ARTIFACT_DIR),
    "config": {
        "ridge_alpha": RIDGE_ALPHA,
        "top_k": TOP_K,
        "rebalance_every_n_days": REBALANCE_EVERY_N_DAYS,
        "primary_label": PRIMARY_LABEL,
        "notional_per_leg_usd": NOTIONAL_PER_LEG_USD,
    },
    "n_predictions": int(len(predictions)),
    "n_offline_signals": len(offline_tape),
    "backtest_final_value": float(backtest_results["final_value"]),
    "backtest_total_return_pct": float(backtest_results["total_return_pct"]),
    "execution_plane": {
        "venue": "Alpaca paper equities",
        "credentials_present": HAS_ALPACA,
        "submit_enabled": SUBMISSION_ELIGIBLE,
        "mode": "alpaca_paper" if SUBMISSION_ELIGIBLE else "offline_dry_run_replay",
    },
    "latest_cross_section_ts": str(latest_ts),
    "intended_basket": intended_basket,
    "attempted_basket": attempted_basket,
    "accepted_basket": accepted_basket,
    "failed_basket": failed_basket,
    "offline_last_basket": last_offline_basket,
    "offline_last_rebalance_date": last_offline_date,
    "basket_overlap": basket_overlap,
    "execution": exec_results,
}
run_path = RUNS_DIR / f"run_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
with open(run_path, "w") as f:
    json.dump(run_record, f, indent=2, default=str)
print(f"Run metadata: {display_path(run_path)}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - **配置 Alpaca 凭据时不使用模拟组件；否则执行层采用离线空运行重放。** 两种模式共用相同的预测带和离线
#   参考信号，区别只有经纪商会话。
# - **训练截止于 `LABEL_AVAILABLE_AS_OF`，而不是 `LIVE_WINDOW_START - 1`。** 实盘窗口边界处的
#   `fwd_ret_21d` 标签会读取未来 21 天价格，这些价格本身就在预测窗口内；将训练掩码限制在
#   `LABEL_AVAILABLE_AS_OF`，可以确保拟合数据严格早于实盘窗口。`feature_cutoff_date` 和
#   `label_available_as_of` 都会持久化到 `training_metadata.json`。
# - **四类订单状态（`intended / attempted / accepted / failed`）构成第 26 章的监控契约。** 运行记录会
#   分别保存每类信息，因此可直接针对 `failed_basket` 设置告警，无需重新解析逐腿状态。
# - **部署产物与案例研究注册表分开管理。** 超参数会从研究阶段沿用到部署阶段，但不会沿用训练权重——
#   部署拟合使用扩展面板进行一次训练，而非案例研究中的滚动窗口交叉验证。
# - **仅使用金融特征子集是有意的运行简化，但并非没有代价。** 去除模型型特征族可将重新拟合时间从数
#   分钟缩短至数秒。另一方面，本 Notebook 沿用的 alpha 可能是在部署未使用的特征集上选出的；运行时会
#   将被舍弃特征列出，而不隐瞒这一点。本例没有衡量其对预测质量的影响；要测量这一影响，需针对部署
#   自身的特征集重新搜索。
# - **本 Notebook 每次运行只重新拟合一次，但不决定运行频率。** 可以每天基于持久化产物重新执行预测和
#   离线参考，而模型拟合频率低得多。此处未实现这种分离——产物中包含 `trained_at`，供调度器使用；
#   第 26 章会继续讨论运行频率解耦。
