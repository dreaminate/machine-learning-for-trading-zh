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
# <a id="quantconnect-deployment-prediction-export-bridge"></a>
#
# # QuantConnect 部署：预测导出桥接
#
# **Docker 镜像**：`ml4t`
#
# **书中对应内容**：第 25 章第 25.4 节（QuantConnect 与托管平台）
#
# 托管平台可以运行回测并路由订单，但不会运行本书的特征流水线。若使用平台支持的语言重新实现该流水线，
# 就会产生第二套实现，而 [`01_unified_framework_demo`](01_unified_framework_demo.ipynb) 整篇讨论的正是
# 为什么应避免这样做。
#
# 解决办法是移动系统边界。模型留在本地，只将输出传到平台：每个日期、每个代码对应一个评分的预测文件，
# 平台读取后再构建投资组合。平台上运行的内容就只是几十行仓位规则，不包含推理；改变阈值后只需重新
# 回测，而不必重新训练。
#
# 代价是平台只能交易文件覆盖的日期，因此实盘部署需要持续生成预测文件的任务。本 Notebook 构建导出
# 文件及其读取算法，并说明这种模式在哪些情况下不再适用。
#
# **学习目标**
# - 将模型预测导出为外部平台可读取的文件，并保留说明其来源运行所需的信息。
# - 阅读一个只包含投资组合规则、不执行推理的平台算法。
# - 判断何时适合使用预计算预测作为边界，何时应采用平台内推理。
#
# **前置条件**：ETF 案例研究（生成此处导出的预测），以及自托管替代方案
# [`01_unified_framework_demo`](01_unified_framework_demo.ipynb)。

# %% [markdown]
# <a id="1-load-predictions-from-the-etfs-pipeline"></a>
#
# ## 1. 从 ETF 流水线加载预测
#
# ETF 案例研究的注册表保存了所有训练运行、预测集和回测结果。从中导出预测前，首先需要决定导出哪一组，
# 并确保选择过程可复现。

# %%
"""导出供 LEAN 算法读取的机器学习预测。"""

import hashlib
import json
import sqlite3

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import polars as pl
from demo_artifacts import normalize_demo_predictions

from utils.paths import display_path, get_case_study_dir, get_output_dir, registry_readonly_uri
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `PREDICTION_THRESHOLD` 是持有某代码多头所需的预测收益下限。设为零时，所有正预测都可作为候选，
# 股票池范围最大；下方两张图会展示调整阈值对持仓广度的影响。
#
# 两个固定值使该导出过程可复现。`EXPECTED_TRAINING_HASH` 指定下方注册表查询应选中的配置，
# `EXPECTED_PREDICTIONS_SHA256` 则是该配置生成的预测文件摘要。二者共同确认：本次运行导出的字节与
# 指定运行完全一致。
#
# 注册表文件本身有意不固定。它会为案例研究中的每次运行累积一行，因此每增加内容，摘要都会变化，即使
# 导出选择并未改变。固定整个文件会导致正确导出预测的运行也失败，这是最糟糕的一类检查：实际没有问题，
# 却触发错误。若要有意重新提升案例研究配置，可将任一固定值设为 `None`，以报告观测值而非断言其等于
# 特定值。

# %% tags=["parameters"]
PREDICTION_THRESHOLD = 0.0
EXPECTED_TRAINING_HASH = "ab5300c0cda4"
EXPECTED_PREDICTIONS_SHA256 = "2efad22dbf40464939d143745116165c6447c3e4dfd154bd608dda8653b52925"
EXPORT_PATH = get_output_dir(25, "quantconnect_export") / "ml4t_qc_predictions.json"


# %% [markdown]
# 注册表通过 `mode=ro` 以只读方式打开。`immutable=1` 是另一项承诺：数据库打开期间不会发生变化，因此
# SQLite 可以跳过锁定和 WAL 恢复。但若数据库包含尚未检查点化的预写日志，以不可变方式读取就会看到
# WAL 之前的主文件，可能静默选择过时配置，或显示某张表不存在。对于下载的产物包（其目录树不可写），
# 这一承诺成立；对于可能正在被参数搜索写入的实时案例目录，则不成立。`registry_readonly_uri` 会根据
# 目录状态作出判断。

# %%
case_study_dir = get_case_study_dir("etfs")
registry_path = case_study_dir / "run_log" / "registry.db"
registry_hash_before = hashlib.sha256(registry_path.read_bytes()).hexdigest()

registry_uri = registry_readonly_uri(registry_path)
with sqlite3.connect(registry_uri, uri=True) as conn:
    winner = conn.execute(
        """SELECT ps.training_hash, br.backtest_hash, br.stage, bm.sharpe
           FROM backtest_runs br
           JOIN backtest_metrics bm ON br.backtest_hash = bm.backtest_hash
           JOIN prediction_sets ps ON br.prediction_hash = ps.prediction_hash
           JOIN training_runs t ON t.training_hash = ps.training_hash
           WHERE br.stage IN ('signal', 'allocation', 'risk_overlay')
             AND ps.split = 'validation'
             AND EXISTS (
                 SELECT 1 FROM prediction_sets h
                 JOIN training_runs ht ON ht.training_hash = h.training_hash
                 WHERE h.split = 'holdout'
                   AND ht.family = t.family
                   AND ht.config_name = t.config_name
                   AND ht.label = t.label
             )
           ORDER BY bm.sharpe DESC LIMIT 1"""
    ).fetchone()
    if winner is None:
        raise RuntimeError("ETF registry has no eligible cross-stage backtest winner")
    selected_family, selected_config, selected_label = conn.execute(
        "SELECT family, config_name, label FROM training_runs WHERE training_hash = ?",
        (winner[0],),
    ).fetchone()
    holdout_rows = conn.execute(
        """SELECT h.prediction_hash FROM prediction_sets h
           JOIN training_runs ht ON ht.training_hash = h.training_hash
           WHERE h.split = 'holdout'
             AND (ht.family, ht.config_name, ht.label) = (
                 SELECT t.family, t.config_name, t.label
                 FROM training_runs t WHERE t.training_hash = ?
             )
           ORDER BY h.prediction_hash""",
        (winner[0],),
    ).fetchall()

assert EXPECTED_TRAINING_HASH in (None, winner[0]), (
    f"The registry now selects a different configuration: {winner[0]}"
)
assert len(holdout_rows) == 1, f"Expected one holdout prediction set, found {len(holdout_rows)}"
prediction_hash = holdout_rows[0][0]
prediction_path = (
    case_study_dir / "run_log" / "predictions" / prediction_hash / "predictions.parquet"
)
prediction_file_hash = hashlib.sha256(prediction_path.read_bytes()).hexdigest()
assert EXPECTED_PREDICTIONS_SHA256 in (None, prediction_file_hash), (
    f"Holdout prediction set provenance changed: {prediction_file_hash}"
)
predictions = normalize_demo_predictions(pl.read_parquet(prediction_path), "symbol")
registry_hash_after_load = hashlib.sha256(registry_path.read_bytes()).hexdigest()
assert registry_hash_after_load == registry_hash_before

horizon_days = int(selected_label.removeprefix("fwd_ret_").removesuffix("d"))
REBALANCE_RULES = {5: ("weekly", "week_start"), 21: ("monthly", "month_start")}
if horizon_days not in REBALANCE_RULES:
    raise ValueError(
        f"no rebalance cadence declared for a {horizon_days}-session horizon "
        f"(label {selected_label}); add one to REBALANCE_RULES"
    )
rebalance_cadence, rebalance_date_rule = REBALANCE_RULES[horizon_days]

print(f"Registry SHA256: {registry_hash_before}")
print(f"Prediction parquet SHA256: {prediction_file_hash}")
print(f"Training hash: {winner[0]} | holdout prediction hash: {prediction_hash}")
print(f"Selection stage: {winner[2]} | backtest hash: {winner[1]}")
print(f"Selected configuration: {selected_family}/{selected_config} on {selected_label}")
print(
    f"Horizon: {horizon_days} sessions -> {rebalance_cadence} rebalance "
    f"(LEAN date_rules.{rebalance_date_rule})"
)

n_dates = predictions["timestamp"].n_unique()
n_symbols = predictions["symbol"].n_unique()

print(f"Loaded {len(predictions):,} predictions")
print(
    f"  Dates: {n_dates:,} ({predictions['timestamp'].min()} to {predictions['timestamp'].max()})"
)
print(f"  Symbols: {n_symbols}")

predictions.head(10)

# %% [markdown]
# 导出的行是**留出集**预测，而非验证集预测；这正是导出的核心意义。验证集预测已用于从多个配置中选出
# 当前配置，因此基于验证集回测同时衡量了选择过程和模型本身。选择过程中没有查看留出窗口，因此在留出集上
# 进行部署回测才有意义。每行对应一个日期、一个代码和一个模型样本外评分。
#
# 将这些评分冻结到文件中，就能分离两条流程。在不改变预测文件的情况下，可以在平台上调整阈值、仓位限制
# 和再平衡频率，因此投资组合规则实验只需重新回测，而无需重新训练。

# %% [markdown]
# <a id="2-export-as-quantconnect-compatible-json"></a>
#
# ## 2. 导出为兼容 QuantConnect 的 JSON
#
# QuantConnect 的 Object Store 接受 JSON。我们会按照
# [QuantConnect 示例项目](https://www.quantconnect.cloud/backtest/37075c225715df9ef4477dc748b1cbf7/?theme=darkly)
# 使用的模式格式化预测（可能需要账户权限）：每个日期一条记录，每条记录中包含代码到预测值的映射。

# %%
# 按日期分组，并生成兼容 QC 的 JSON
date_groups = (
    predictions.sort("timestamp")
    .group_by("timestamp")
    .agg(
        [
            pl.col("symbol").alias("symbols"),
            pl.col("prediction").alias("predictions"),
        ]
    )
    .sort("timestamp")
)

qc_predictions = []
for row in date_groups.iter_rows(named=True):
    date_str = str(row["timestamp"])
    prediction_by_symbol = dict(zip(row["symbols"], row["predictions"], strict=False))
    qc_predictions.append(
        {
            "date": date_str,
            "prediction_by_symbol": prediction_by_symbol,
        }
    )

print(f"Formatted {len(qc_predictions)} daily prediction entries")
print(
    f"First date: {qc_predictions[0]['date']}, symbols: {len(qc_predictions[0]['prediction_by_symbol'])}"
)
print(
    f"Last date:  {qc_predictions[-1]['date']}, symbols: {len(qc_predictions[-1]['prediction_by_symbol'])}"
)

# %%
# 展示一条示例记录
sample = qc_predictions[-1]
sample_symbols = dict(list(sample["prediction_by_symbol"].items())[:5])
print(f"\nSample entry ({sample['date']}):")
for symbol, pred in sample_symbols.items():
    direction = "long" if pred > 0 else "short" if pred < 0 else "neutral"
    print(f"  {symbol}: {pred:+.4f} ({direction})")

# %% [markdown]
# **发现**：每个日期条目都会将代码映射到预测值。正预测会成为多头候选；阈值决定哪些候选进入投资组合。

# %%
# 写入磁盘
json_str = json.dumps(qc_predictions, indent=2)
EXPORT_PATH.write_text(json_str)

file_size_kb = EXPORT_PATH.stat().st_size / 1024
print(f"Exported to {display_path(EXPORT_PATH)}")
print(f"  File size: {file_size_kb:.0f} KB")
print(f"  Entries: {len(qc_predictions)} dates")

# %% [markdown]
# **发现**：完整预测历史可以导出到一个紧凑的 JSON 文件。在 QuantConnect 上，可在 Research Notebook 中
# 通过 `qb.object_store.save('research-to-backtest-factors.json', json_str)` 将其上传到 Object Store，
# 并使用第 3 节 LEAN 算法读取的相同文件名。
#
# **交易含义**：文件较小意味着迭代速度快。调整阈值或增加风险筛选器，无需重新上传预测。

# %% [markdown]
# <a id="3-the-lean-algorithm"></a>
#
# ## 3. LEAN 算法
#
# 算法文件刻意保持精简。所有特征工程和模型推理都在研究步骤（本书流水线）中完成；算法只负责读取预测
# 并进行再平衡。
#
# 这就是[QuantConnect 示例项目](https://www.quantconnect.cloud/backtest/37075c225715df9ef4477dc748b1cbf7/?theme=darkly)
# 中实际使用的模式。

# %% [markdown]
# <a id="custom-universe-reading-predictions-from-object-store"></a>
#
# ### 自定义股票池：从 Object Store 读取预测
#
# `PredictionUniverse` 类定义了自定义数据源，用于读取我们导出的 JSON。LEAN 会按日期逐步将其传入算法。
#
# ```python
# class PredictionUniverse(PythonData):
#     def get_source(self, config, date, is_live_mode):
#         return SubscriptionDataSource(
#             'research-to-backtest-factors.json',
#             SubscriptionTransportMedium.OBJECT_STORE,
#             FileFormat.UNFOLDING_COLLECTION
#         )
#
#     def reader(self, config, line, date, is_live):
#         objects = []
#         for obj in json.loads(line):
#             end_time = datetime.strptime(obj["date"], "%Y-%m-%d")
#             for ticker, prediction in obj['prediction_by_symbol'].items():
#                 stock = PredictionUniverse()
#                 stock.symbol = Symbol.create(
#                     ticker, SecurityType.EQUITY, Market.USA
#                 )
#                 stock.end_time = end_time
#                 stock.value = prediction
#                 objects.append(stock)
#         return BaseDataCollection(
#             objects[-1].end_time, config.symbol, objects
#         )
# ```
#
# `UNFOLDING_COLLECTION` 格式会让 LEAN 按日期逐条传输数据，因此算法只会看到各历史日期当时可用的数据。

# %% [markdown]
# <a id="algorithm-select-and-rebalance"></a>
#
# ### 算法：筛选与再平衡
#
# 算法会订阅预测值为正的资产，并构建等权投资组合。再平衡频率从已提升配置的标签中读取：配置生成的
# 信号代表对给定交易日范围的预测，持仓时间超过该范围就意味着依据已经过期的预测进行交易。
#
# 调度配置会根据该频率生成，而不会在此手写，因此不会出现第二个过时的周期定义。预测周期本身也以相同
# 原则推导：若说明文本写着按月再平衡，而案例研究部署的是五个交易日信号，就会产生 Notebook 无法检测
# 的错误。

# %%
ALGORITHM_TEMPLATE = """class PredictionUniverseAlgorithm(QCAlgorithm):
    def initialize(self):
        self.set_start_date(2020, 1, 1)
        self.set_cash(100_000)
        self.settings.seed_initial_prices = True
        self._return_prediction_threshold = {threshold}

        self.universe_settings.resolution = Resolution.DAILY
        self._universe = self.add_universe(
            PredictionUniverse, self._select_assets
        )

        # Rebalance {cadence} to match the {horizon}-session prediction horizon.
        # The universe still streams daily; only the rebalance is throttled.
        self.schedule.on(
            self.date_rules.{date_rule}('SPY'),
            self.time_rules.at(8, 0),
            self._rebalance,
        )

    def _select_assets(self, data):
        return [
            stock.symbol for stock in data
            if stock.value > self._return_prediction_threshold
        ]

    def _rebalance(self):
        symbols = self._universe.selected
        if not symbols:
            return
        targets = [
            PortfolioTarget(symbol, 1 / len(symbols))
            for symbol in symbols
        ]
        self.set_holdings(targets, True)
"""

algorithm_source = ALGORITHM_TEMPLATE.format(
    threshold=PREDICTION_THRESHOLD,
    cadence=rebalance_cadence,
    horizon=horizon_days,
    date_rule=rebalance_date_rule,
)
algorithm_path = EXPORT_PATH.parent / "main.py"
algorithm_path.write_text(algorithm_source)
print(algorithm_source)
print(f"Written to {display_path(algorithm_path)}")

# %% [markdown]
# 算法大约只有三十行，并与预测文件一同发布，确保两者保持配套。阈值、权重和再平衡频率都在算法中，
# 修改它们无需改动模型。
#
# 再平衡频率是推导得到的，而非手动声明，这一点值得注意。它来自所选配置自身的标签：五个交易日预测
# 每周再平衡，使仓位在下一条信号形成之前平仓。若频率在此处写成常量，当所选配置改用不同预测周期时，
# 算法就会按照与信号不匹配的计划交易，而且没有任何提示。

# %% [markdown]
# <a id="4-running-on-quantconnect"></a>
#
# ## 4. 在 QuantConnect 上运行
#
# <a id="cloud-path-no-local-setup"></a>
#
# ### 云端路径（无需本地设置）
#
# 一个示例项目展示了预计算预测模式：
#
# **[查看回测结果](https://www.quantconnect.cloud/backtest/37075c225715df9ef4477dc748b1cbf7/?theme=darkly)**
#
# 使用方法：
# 1. 创建免费的 QuantConnect 账户。
# 2. 若账户具有权限，则打开或克隆该项目。
# 3. 将预测 JSON 上传到 Object Store，并命名为 `research-to-backtest-factors.json`（算法读取的文件名）。
# 4. 运行回测。
#
# 该项目中的 Research Notebook 展示了如何使用 QuantConnect 自带的 S&P 500 数据训练模型并导出预测。
# 上方导出步骤生成相同的 JSON 格式，因此你可以替换为自己的预测。
#
# <a id="local-docker-path-optional"></a>
#
# ### 本地 Docker 路径（可选）
#
# QuantConnect 在 [LEAN CLI 指南](https://www.quantconnect.com/docs/v2/lean-cli) 中说明了受支持的
# 本地工作流。CLI 使用 Docker 初始化项目、运行 LEAN 并收集回测结果。请参阅该指南获取当前安装和身份
# 验证命令；上方生成的导出文件仍作为 Object Store 输入。

# %% [markdown]
# <a id="5-prediction-signal-analysis"></a>
#
# ## 5. 预测信号分析
#
# 部署前，应检查预测分布是否合理。

# %%
# 分析导出的预测
positive = predictions.filter(pl.col("prediction") > PREDICTION_THRESHOLD)
negative = predictions.filter(pl.col("prediction") <= PREDICTION_THRESHOLD)

print("Prediction Distribution:")
print(f"  Total:    {len(predictions):,}")
print(f"  Long:     {len(positive):,} ({100 * len(positive) / len(predictions):.1f}%)")
print(f"  Excluded: {len(negative):,} ({100 * len(negative) / len(predictions):.1f}%)")
print(f"  Mean:     {predictions['prediction'].mean():.4f}")
print(f"  Std:      {predictions['prediction'].std():.4f}")

# 每个日期的平均持仓数量
portfolio_sizes = (
    predictions.filter(pl.col("prediction") > PREDICTION_THRESHOLD)
    .group_by("timestamp")
    .agg(pl.col("symbol").count().alias("n_holdings"))
)

print(f"\nPortfolio Size (equal-weight, threshold={PREDICTION_THRESHOLD}):")
print(f"  Mean:   {portfolio_sizes['n_holdings'].mean():.1f} holdings/day")
print(f"  Min:    {portfolio_sizes['n_holdings'].min()}")
print(f"  Max:    {portfolio_sizes['n_holdings'].max()}")

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.hist(
    predictions["prediction"].to_numpy(),
    bins=50,
    color=COLORS["blue"],
    edgecolor=COLORS["silver"],
    linewidth=0.4,
)
ax.axvline(PREDICTION_THRESHOLD, color=COLORS["amber"], linewidth=1.5, label="Long threshold")
ax.set(xlabel=f"Predicted {horizon_days}-day return", ylabel="Prediction count")
ax.legend(frameon=False)
add_message_title(
    ax,
    "Most predicted returns sit close to zero",
    subtitle="ETF holdout predictions at the promoted configuration's horizon; the vertical "
    "line is the long threshold",
)
show_with_alt(
    fig,
    f"Histogram of {len(predictions):,} predicted {horizon_days}-session returns, concentrated "
    f"near zero and roughly symmetric, with a vertical line at the long threshold of "
    f"{PREDICTION_THRESHOLD:g}. {len(positive):,} of them fall above it.",
)

# %%
portfolio_sizes = portfolio_sizes.sort("timestamp")
fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.plot(
    portfolio_sizes["timestamp"].to_list(),
    portfolio_sizes["n_holdings"].to_list(),
    color=COLORS["blue"],
    linewidth=1.2,
)
ax.axhline(
    portfolio_sizes["n_holdings"].mean(),
    color=COLORS["amber"],
    linewidth=1.2,
    linestyle="--",
    label="Mean breadth",
)
ax.set(xlabel="Holdout date", ylabel="Long positions")
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.tick_params(axis="x", labelrotation=30)
for label in ax.get_xticklabels():
    label.set_horizontalalignment("right")
ax.legend(frameon=False)
add_message_title(
    ax,
    "Breadth swings day to day, and the threshold is what decides it",
    subtitle="Daily count of ETF predictions above the long threshold",
)
show_with_alt(
    fig,
    "Line chart of the daily count of positive predictions across the holdout window, ranging "
    f"between {portfolio_sizes['n_holdings'].min()} and "
    f"{portfolio_sizes['n_holdings'].max()} names against a dashed line at the mean of "
    f"{portfolio_sizes['n_holdings'].mean():.1f}.",
)

# %% [markdown]
# 这两张图共同构成一条论证。直方图表示模型输出，折线图表示据此构建的投资组合，两者之间唯一的变量是
# 阈值。提高阈值后，第二张图中的大多数日期只剩下少量股票；降低阈值后，投资组合范围则接近整个股票池。
#
# 这就是预计算预测模式带来的职责分离。阈值是在平台上通过读者可见的代码作出的投资组合构建决策，而预测
# 文件不会随阈值变化而改变。若将阈值决策放进模型，每次修改都需要重新训练。

# %% [markdown]
# <a id="6-two-deployment-workflows-compared"></a>
#
# ## 6. 两种部署工作流比较
#
# 预计算预测模式是机器学习策略两种部署方式之一。具体选择取决于预测更新频率，以及投资组合规则所需的
# 迭代速度。
#
# | 方面 | 预计算预测 | 平台内推理 |
# |--------|----------------------|------------------|
# | **流水线** | 离线训练、导出 JSON，然后读取预测 | 离线训练、序列化模型，然后调用 `predict()` |
# | **迭代速度** | 阈值/权重变更复用冻结分数 | 阈值/权重调整可局部完成；模型变化则需重新推理 |
# | **预测新鲜度** | 导出时冻结 | 始终使用最新预测 |
# | **可复现性** | 输入稳定：版本化引擎规则下使用相同 JSON | 取决于模型和运行时版本 |
# | **适用场景** | 投资组合规则实验、滚动窗口分析 | 使用流式数据的实盘交易 |
# | **本书流水线** | 第 7–15 章，导出后由第 25 章 QC Notebook 使用 | 模型序列化后在 `Initialize()` 中加载 |
#
# 两种工作流都有效。本书流水线自然会生成预计算预测（每个模型、标签和折对应一次运行），因此在回测中，
# 导出模式的使用门槛更低。对于实盘交易，QuantConnect 的 [机器学习文档](https://www.quantconnect.com/docs/v2/writing-algorithms/machine-learning/key-concepts)
# 说明了如何通过序列化模型实现平台内推理。

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# 本 Notebook 演示了连接本书机器学习流水线和 QuantConnect LEAN 引擎的预测导出桥接：
#
# 1. **加载**上方打印的确切注册表哈希对应的 ETF 留出预测输出。
# 2. **导出**为兼容 QC 的 JSON（Object Store 格式）。
# 3. **展示**约 30 行、用于读取预测的 LEAN 算法。
# 4. **链接**到 QuantConnect Cloud 上的示例项目。
# 5. **比较**预计算预测与平台内推理两种部署工作流。
#
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **职责分离**：机器学习流水线（第 7–15 章）生成预测；部署平台（QuantConnect 或自托管环境）负责投资
#    组合构建和执行。修改其中之一无需更改另一个。
# 2. **预计算预测可以快速迭代**：模型训练成本已经付出，因此测试不同阈值、仓位限制或再平衡规则只需数秒。
# 3. **平台选择属于基础设施决策**：QuantConnect 提供数据、执行和托管；自托管路径
#   （`unified_framework_demo`、`ml4t-backtest`）更灵活。预测格式可以在两者之间移植。
#
# **下一步**：参阅 `unified_framework_demo` 和 `etfs_deployment_loop` 了解自托管路径，或参阅
# `pipeline_verification` 了解系统化的一致性测试。

# %%
registry_hash_final = hashlib.sha256(registry_path.read_bytes()).hexdigest()
assert registry_hash_final == registry_hash_before
print(f"Registry unchanged after export and analysis: {registry_hash_final}")
