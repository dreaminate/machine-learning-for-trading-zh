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
# <a id="lee-ready-trade-classification-validation"></a>
#
# # Lee-Ready 成交分类验证
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 使用 DataBento XNAS-ITCH MBO 数据作为基准，量化 Lee-Ready 算法识别成交主动方的效果。
# 该数据包含真实的主动方标记。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 从 DataBento MBO 消息重建 LOB，并把成交与同时点的报价中间价对齐。
# - 应用 Lee-Ready 的 quote-test + tick-test 级联规则，并与只使用 tick test 的准确率比较。
# - 阅读按日拆分的结果（NVDA，5 个交易日），复现 §3.4 报告的 tick-only 与 Lee-Ready
#   分类准确率约 16 个百分点的差距。
#
# <a id="book-reference"></a>
#
# ## 图书对应位置
#
# §3.4“采样艺术”中的 Lee-Ready 小节（表 3.3）。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - DataBento XNAS-ITCH MBO parquet 位于
#   `data/equities/market/microstructure/market_by_order/{SYMBOL}/`
#   （通过 `data/equities/market/microstructure/mbo_download.py` 下载）。
#
# <a id="decision-time-vs-exchange-time"></a>
#
# ## 决策时间与交易所时间
#
# 本验证使用 **交易所时间戳** 对齐成交和报价，这与真实标签的时间戳口径一致。
# 实盘交易存在观测延迟，因此决策时实际可见的报价会落后于交易所状态。任何依赖此类分类的
# 回测都应施加保守延迟：共址环境约 1ms，零售环境约 10ms。
#
# ---

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
"""Lee-Ready 成交方向分类验证：以 Databento 主动成交方向标签为基准。"""

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

# 导入 MBO 数据加载器
from data import load_mbo_data

# ML4T 路径解析
from utils.paths import get_output_dir
from utils.style import COLORS, show_with_alt

# %% tags=["parameters"]
SYMBOL = "NVDA"
MAX_ROWS = 0  # 0 表示每个文件不限制行数。
MAX_VALIDATION_DAYS = 5  # 多日验证最多使用的交易日数。

# %%
# 将 0 规范化为不限制行数。
if MAX_ROWS == 0:
    MAX_ROWS = None
# 通过标准 loader 获取文件路径，同时处理新旧路径解析。
data_files = load_mbo_data(symbols=[SYMBOL], list_files=True)
SYMBOL_DIR = data_files[0].parent if data_files else None
OUTPUT_DIR = get_output_dir(3, "algoseek")

# 检查数据可用性；文件已通过 `load_mbo_data` 加载。
print(f"Symbol: {SYMBOL}")
print(f"Data files: {len(data_files)}")
if data_files:
    print(f"First file: {data_files[0].name}")

# %% [markdown]
# <a id="1-load-databento-mbo-data"></a>
#
# ## 1. 加载 DataBento MBO 数据
#
# DataBento MBO 格式：
# - `action`：A（Add）、C（Cancel）、F（Fill）、M（Modify）、T（Trade）、R（Clear）
# - `side`：B（Bid/Buy）、A（Ask/Sell）、N（None）
# - `price`：定点整数，以纳美元计价，需要除以 1e9
# - `size`：订单或成交数量
# - `order_id`：唯一订单引用
# - `timestamp`：交易所时间戳


# %%
def load_databento_mbo(file_path: Path, max_rows: int | None = None) -> pl.DataFrame:
    """加载并规范化 DataBento MBO 数据。

    兼容仓库中两种文件布局：Download Center 文件使用 ``timestamp`` 列，而 API 下载器（``mbo_download.py``）使用
    ``ts_event``。这里统一重命名为 ``timestamp``，并按交易所本地时间筛选常规交易时段，确保夏令时切换前后窗口都正确。
    """
    df = pl.read_parquet(file_path)

    # 应用行数限制
    if max_rows is not None:
        df = df.head(max_rows)

# 统一事件时间列的名称（API 文件使用 `ts_event`）。
    if "timestamp" not in df.columns and "ts_event" in df.columns:
        df = df.rename({"ts_event": "timestamp"})

# DataBento 时间戳采用 UTC；为下游代码保留不带时区的 UTC 时间列。
    df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))

    # 必要时把定点价格转换为美元
    if "price" in df.columns and df["price"].max() > 1_000_000:
        df = df.with_columns((pl.col("price") / 1e9).alias("price"))

# 常规交易时段按交易所本地时钟定义，因此筛选前需要转换时区；固定的 UTC 时间窗口在一年中的一半时间会偏差一小时。
    _et = pl.col("timestamp").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    df = df.filter(
        ((_et.dt.hour() > 9) | ((_et.dt.hour() == 9) & (_et.dt.minute() >= 30)))
        & (_et.dt.hour() < 16)
    )

# 按时间排序后，时间戳相同的成交之间仍没有确定顺序；这只会影响 Tick Test 对“上一笔成交”的定义。
    return df.sort("timestamp")


# %%
# 加载首个交易日用于单日验证。
sample_df = None
if data_files:
    sample_df = load_databento_mbo(data_files[0], max_rows=MAX_ROWS)
    print(f"Loaded {len(sample_df):,} messages")

    # Action 分布。
    action_counts = sample_df.group_by("action").len().sort("len", descending=True)
    print("\nAction distribution:")
    for row in action_counts.iter_rows():
        print(f"  {row[0]}: {row[1]:,}")

# %% [markdown]
# <a id="2-lee-ready-classification-with-lob-reconstruction"></a>
#
# ## 2. 基于 LOB 重建的 Lee-Ready 分类
#
# Lee-Ready 算法（1991）：
# 1. **报价检验**：比较成交价与中间价
#    - 高于中间价 -> 主动买入
#    - 低于中间价 -> 主动卖出
# 2. **Tick 检验**（成交价等于中间价时回退）：
#    - 高于上一笔成交价 -> 买入
#    - 低于上一笔成交价 -> 卖出
#
# 关键实现细节：处理成交时必须持续维护 LOB 状态，才能取得每笔成交时点的正确中间价。


# %%
def _update_book(
    action: str,
    side: str,
    price: float,
    size: int,
    order_id: int,
    book: dict[str, Counter],
    order_registry: dict[int, dict],
) -> dict[str, Counter]:
    """把会影响订单簿的 R/A/M/C/F 动作应用到 LOB 状态。"""
    if action == "R":  # 清空订单簿
        book = {"B": Counter(), "A": Counter()}
        order_registry.clear()

    elif action == "A":  # 新增订单
        order_registry[order_id] = {"side": side, "price": price, "size": size}
        book[side][price] += size

    elif action == "M":  # 修改订单
        if order_id in order_registry:
            old = order_registry[order_id]
            book[old["side"]][old["price"]] -= old["size"]
            if book[old["side"]][old["price"]] <= 0:
                del book[old["side"]][old["price"]]
            order_registry[order_id] = {"side": side, "price": price, "size": size}
            book[side][price] += size

    elif action in ("C", "F"):  # 撤单或成交填充
        if order_id in order_registry:
            reg = order_registry[order_id]
            book[reg["side"]][reg["price"]] -= size
            if book[reg["side"]][reg["price"]] <= 0:
                del book[reg["side"]][reg["price"]]
            reg["size"] -= size
            if reg["size"] <= 0:
                del order_registry[order_id]

    return book


# %% [markdown]
# <a id="apply-lee-ready-classification"></a>
#
# ### 应用分类规则
# 使用 quote test 推断成交方向，并以 tick test 作为后备方法。


# %%
def _apply_lee_ready(
    price: float,
    book: dict[str, Counter],
    last_price: float | None,
    last_tick_dir: int,
) -> tuple[int, int]:
    """应用 Lee-Ready quote test 与 tick test 回退，返回分类及更新后的 tick 方向。"""
    if book["B"] and book["A"]:
        best_bid = max(book["B"].keys())
        best_ask = min(book["A"].keys())
        midpoint = (best_bid + best_ask) / 2

        # 报价检验（Quote Test）
        if price > midpoint:
            lee_ready = 1  # 主动买入
        elif price < midpoint:
            lee_ready = -1  # 主动卖出
        else:
            # 成交价位于中间价时，使用 tick test
            if last_price is not None:
                if price > last_price:
                    last_tick_dir = 1
                elif price < last_price:
                    last_tick_dir = -1
            lee_ready = last_tick_dir
    else:
        # 无可用订单簿时，只使用 tick test
        if last_price is not None:
            if price > last_price:
                lee_ready = 1
            elif price < last_price:
                lee_ready = -1
            else:
                lee_ready = last_tick_dir
        else:
            lee_ready = 0

    return lee_ready, last_tick_dir


# %% [markdown]
# <a id="classify-trades-via-lee-ready"></a>
#
# ### 使用 Lee-Ready 对成交分类
# 遍历 MBO 消息，维护订单簿状态，并对每笔成交分类。


# %%
def classify_trades_lee_ready_databento(
    df: pl.DataFrame, show_progress: bool = True
) -> pl.DataFrame:
    """在 Databento MBO 数据上使用 Lee-Ready 规则分类成交方向。

    处理消息时持续维护 LOB 状态，以取得成交时刻的准确中间价。

    参数
    ----
    df : pl.DataFrame
        Databento MBO 数据，包含 action、side、price、size、order_id 与 timestamp。
    show_progress : bool
        是否显示处理进度。

    返回
    ----
    pl.DataFrame
        成交分类结果，包含 timestamp、price、size、ground_truth、lee_ready 与 correct。
    """
    order_registry: dict[int, dict] = {}
    book: dict[str, Counter] = {"B": Counter(), "A": Counter()}
    classified_trades = []
    last_price = None
    last_tick_dir = 0

    cols_df = df.select(["timestamp", "action", "side", "price", "size", "order_id"])
    if show_progress:
        print(f"Processing {len(cols_df):,} messages...")

    for row in cols_df.iter_rows(named=True):
        action, side, price, size = row["action"], row["side"], row["price"], row["size"]
        order_id, ts = row["order_id"], row["timestamp"]

        if side == "N" and action != "T":
            continue

        if action in ("R", "A", "M", "C", "F"):
            book = _update_book(action, side, price, size, order_id, book, order_registry)

        elif action == "T":
            # 取得验证标签；Databento 直接提供主动成交方向
            ground_truth = 1 if side == "B" else (-1 if side == "A" else 0)
            if ground_truth == 0:
                continue

            lee_ready, last_tick_dir = _apply_lee_ready(price, book, last_price, last_tick_dir)
            classified_trades.append(
                {
                    "timestamp": ts,
                    "price": price,
                    "size": size,
                    "ground_truth": ground_truth,
                    "lee_ready": lee_ready,
                    "correct": int(ground_truth == lee_ready),
                }
            )
            last_price = price

    print(f"Classified {len(classified_trades):,} trades")
    return pl.DataFrame(classified_trades)


# %% [markdown]
# <a id="3-run-validation"></a>
#
# ## 3. 单日验证


# %%
results = None
if sample_df is not None and len(sample_df) > 1000:
    results = classify_trades_lee_ready_databento(sample_df)

    if len(results) > 0:
        # 计算准确率
        accuracy = results["correct"].mean() * 100

        # 按真实方向拆分
        buy_trades = results.filter(pl.col("ground_truth") == 1)
        sell_trades = results.filter(pl.col("ground_truth") == -1)

        buy_accuracy = buy_trades["correct"].mean() * 100 if len(buy_trades) > 0 else 0
        sell_accuracy = sell_trades["correct"].mean() * 100 if len(sell_trades) > 0 else 0

        print("\n" + "=" * 50)
        print("LEE-READY VALIDATION RESULTS")
        print("=" * 50)
        print(f"\nTotal trades classified: {len(results):,}")
        print(f"Overall accuracy: {accuracy:.2f}%")
        print("\nBy ground truth:")
        print(f"  Buy-initiated:  {buy_accuracy:.2f}% ({len(buy_trades):,} trades)")
        print(f"  Sell-initiated: {sell_accuracy:.2f}% ({len(sell_trades):,} trades)")

        # 混淆矩阵
        true_pos_buy = results.filter(
            (pl.col("ground_truth") == 1) & (pl.col("lee_ready") == 1)
        ).height
        false_neg_buy = results.filter(
            (pl.col("ground_truth") == 1) & (pl.col("lee_ready") != 1)
        ).height
        true_pos_sell = results.filter(
            (pl.col("ground_truth") == -1) & (pl.col("lee_ready") == -1)
        ).height
        false_neg_sell = results.filter(
            (pl.col("ground_truth") == -1) & (pl.col("lee_ready") != -1)
        ).height

        print("\nConfusion matrix:")
        print(f"  True Buy  (GT=B, LR=B): {true_pos_buy:,}")
        print(f"  False Buy (GT=B, LR≠B): {false_neg_buy:,}")
        print(f"  True Sell (GT=A, LR=A): {true_pos_sell:,}")
        print(f"  False Sell(GT=A, LR≠A): {false_neg_sell:,}")

# %% [markdown]
# <a id="4-multi-day-validation"></a>
#
# ## 4. 多日验证
#
# 在多个交易日上运行验证，以获得稳健统计量。


# %%
def validate_multiple_days(
    data_files: list,
    max_files: int | None = None,
    show_progress: bool = True,
    max_rows_per_file: int | None = None,
) -> pl.DataFrame:
    """跨多个交易日运行 Lee-Ready 验证。"""
    all_results = []

    files_to_process = data_files[:max_files] if max_files else data_files

    rows_limit = max_rows_per_file

    for i, file in enumerate(files_to_process):
        print(f"Processing day {i + 1}/{len(files_to_process)}: {file.name}")
        try:
            df = load_databento_mbo(file, max_rows=rows_limit)
            if len(df) > 1000:
                day_results = classify_trades_lee_ready_databento(df, show_progress=False)
                if len(day_results) > 0:
                    date_str = file.stem.split("-")[-1].split(".")[0]
                    day_results = day_results.with_columns(pl.lit(date_str).alias("timestamp"))
                    all_results.append(day_results)
        except Exception as e:
            print(f"Error processing {file.name}: {e}")

    if all_results:
        return pl.concat(all_results)
    return pl.DataFrame()


# %%
multi_day_results = None
if data_files:
    multi_day_results = validate_multiple_days(
        data_files, max_files=MAX_VALIDATION_DAYS, max_rows_per_file=MAX_ROWS
    )

    if multi_day_results is not None and len(multi_day_results) > 0:
        print("\n" + "=" * 50)
        print("MULTI-DAY VALIDATION SUMMARY")
        print("=" * 50)

        # 总体准确率
        overall_accuracy = multi_day_results["correct"].mean() * 100
        print(f"\nTotal trades: {len(multi_day_results):,}")
        print(f"Overall accuracy: {overall_accuracy:.2f}%")

        # 逐日结果
        daily_stats = (
            multi_day_results.group_by("timestamp")
            .agg(
                [
                    pl.len().alias("trades"),
                    (pl.col("correct").sum() / pl.len() * 100).alias("accuracy"),
                ]
            )
            .sort("timestamp")
        )
        print("\nDaily breakdown:")
        for row in daily_stats.iter_rows():
            print(f"  {row[0]}: {row[2]:.2f}% ({row[1]:,} trades)")

# %% [markdown]
# <a id="5-compare-to-tick-test-only"></a>
#
# ## 5. 与仅使用 Tick Test 比较
#
# 比较 Lee-Ready（报价检验加 tick test）与仅使用 tick test 的分类结果。


# %%
def classify_tick_test_only(df: pl.DataFrame, show_progress: bool = True) -> pl.DataFrame:
    """只使用 tick test 分类成交，不使用 quote test。"""
    trades = df.filter(pl.col("action") == "T").filter(pl.col("side").is_in(["B", "A"]))

    if len(trades) == 0:
        return pl.DataFrame()

    # 添加验证标签
    trades = trades.with_columns(
        pl.when(pl.col("side") == "B")
        .then(1)
        .when(pl.col("side") == "A")
        .then(-1)
        .otherwise(0)
        .alias("ground_truth")
    )

    # Tick test：与上一笔成交价比较
    trades = trades.with_columns(
        pl.when(pl.col("price") > pl.col("price").shift(1))
        .then(1)
        .when(pl.col("price") < pl.col("price").shift(1))
        .then(-1)
        .otherwise(0)
        .alias("tick_test")
    )

    # zero-tick 处理：沿用最近一次非零方向
    classified = []
    last_dir = 0
    for row in trades.iter_rows(named=True):
        if row["tick_test"] != 0:
            last_dir = row["tick_test"]
        pred = last_dir if row["tick_test"] == 0 else row["tick_test"]
        correct = 1 if pred == row["ground_truth"] else 0
        classified.append(
            {
                "timestamp": row["timestamp"],
                "ground_truth": row["ground_truth"],
                "tick_test": pred,
                "correct": correct,
            }
        )

    return pl.DataFrame(classified)


# %%
if sample_df is not None and len(sample_df) > 1000:
    tick_results = classify_tick_test_only(sample_df)

    if len(tick_results) > 0:
        tick_accuracy = tick_results["correct"].mean() * 100

        print("\n" + "=" * 50)
        print("TICK TEST ONLY RESULTS")
        print("=" * 50)
        print(f"Trades: {len(tick_results):,}")
        print(f"Accuracy: {tick_accuracy:.2f}%")

        # 与 Lee-Ready 结果比较
        if results is not None and len(results) > 0:
            lr_accuracy = results["correct"].mean() * 100
            print("\nComparison:")
            print(f"  Lee-Ready:  {lr_accuracy:.2f}%")
            print(f"  Tick only:  {tick_accuracy:.2f}%")
            print(f"  Improvement: {lr_accuracy - tick_accuracy:.2f}%")

# %% [markdown]
# <a id="6-multi-day-classification-accuracy-table-33"></a>
#
# ## 6. 多日分类准确率（表 3.3）
#
# 准确率按书中表 3.3 报告的同一多日窗口汇总。
#
# Tick test 按两种口径评估，因为它面临报价检验没有的选择：许多成交与前一笔价格相同，规则无从判断。**连续口径**会
# 延用上一次非零方向，因此为每笔成交分类；**非零变动口径**则不为价格不变的成交分类，只在价格发生变化时评分。对比
# 两种口径，可以将规则的准确性与它有数据可用的频率区分开。
#
# 汇总结果写入 Parquet，供书中的表格脚本重新生成表 3.3，无需重新运行本 Notebook。


# %%
def tick_test_cohorts(df: pl.DataFrame) -> dict:
    """返回单日连续 tick test 与非零 tick test 的准确率和覆盖率统计。"""
    trades = df.filter(pl.col("action") == "T").filter(pl.col("side").is_in(["B", "A"]))
    if len(trades) == 0:
        return {"n_trades": 0, "continuous_correct": 0, "nonzero_n": 0, "nonzero_correct": 0}

    # 在函数内部保证单日时间顺序，使依赖 price.shift(1) 的 tick test 不依赖上游排序。
    trades = trades.sort("timestamp")

    trades = trades.with_columns(
        pl.when(pl.col("side") == "B")
        .then(1)
        .when(pl.col("side") == "A")
        .then(-1)
        .otherwise(0)
        .alias("ground_truth"),
        pl.when(pl.col("price") > pl.col("price").shift(1))
        .then(1)
        .when(pl.col("price") < pl.col("price").shift(1))
        .then(-1)
        .otherwise(0)
        .alias("raw_tick"),
    )
    # 连续口径：zero-tick 行沿用最近一次非零方向
    trades = trades.with_columns(
        pl.when(pl.col("raw_tick") == 0)
        .then(None)
        .otherwise(pl.col("raw_tick"))
        .forward_fill()
        .fill_null(0)
        .alias("continuous_tick")
    )
    n_trades = len(trades)
    continuous_correct = (trades["continuous_tick"] == trades["ground_truth"]).sum()
    nonzero = trades.filter(pl.col("raw_tick") != 0)
    nonzero_n = len(nonzero)
    nonzero_correct = (nonzero["raw_tick"] == nonzero["ground_truth"]).sum() if nonzero_n > 0 else 0
    return {
        "n_trades": n_trades,
        "continuous_correct": int(continuous_correct),
        "nonzero_n": int(nonzero_n),
        "nonzero_correct": int(nonzero_correct),
    }


# %%
multi_day_tick_summary = None
if data_files:
    per_day_rows = []
    for i, file in enumerate(data_files[:MAX_VALIDATION_DAYS]):
        print(f"Tick-test day {i + 1}/{MAX_VALIDATION_DAYS}: {file.name}")
        day_df = load_databento_mbo(file, max_rows=MAX_ROWS)
        date_str = file.stem.split("-")[-1].split(".")[0]
        agg = tick_test_cohorts(day_df)
        agg["date"] = date_str
        per_day_rows.append(agg)

    per_day = pl.DataFrame(per_day_rows)
    total_trades = int(per_day["n_trades"].sum())
    total_cont_correct = int(per_day["continuous_correct"].sum())
    total_nonzero_n = int(per_day["nonzero_n"].sum())
    total_nonzero_correct = int(per_day["nonzero_correct"].sum())

    continuous_accuracy = 100.0 * total_cont_correct / max(total_trades, 1)
    nonzero_coverage = 100.0 * total_nonzero_n / max(total_trades, 1)
    nonzero_accuracy = 100.0 * total_nonzero_correct / max(total_nonzero_n, 1)

    lr_total_accuracy = (
        100.0 * float(multi_day_results["correct"].mean())
        if multi_day_results is not None and len(multi_day_results) > 0
        else float("nan")
    )
    lr_total_trades = (
        int(len(multi_day_results))
        if multi_day_results is not None and len(multi_day_results) > 0
        else 0
    )

    print("\n" + "=" * 60)
    print("TABLE 3.3 — CLASSIFICATION ACCURACY (5-day NVDA aggregate)")
    print("=" * 60)
    print(f"Total trades classified: {total_trades:,}")
    print(f"\n{'Method':<24} {'Coverage':>10} {'Accuracy':>10}")
    print(f"{'Lee-Ready (quote+tick)':<24} {'100%':>10} {f'{lr_total_accuracy:.1f}%':>10}")
    print(f"{'Tick test (continuous)':<24} {'100%':>10} {f'{continuous_accuracy:.1f}%':>10}")
    print(
        f"{'Tick test (non-zero)':<24} {f'{nonzero_coverage:.0f}%':>10} {f'{nonzero_accuracy:.1f}%':>10}"
    )

    # 保存表 3.3 汇总，供书稿侧脚本重新生成表格
    output_dir = get_output_dir(3, "databento")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "table_3_3_classification_accuracy.parquet"
    multi_day_tick_summary = pl.DataFrame(
        [
            {
                "method": "Lee-Ready (quote+tick)",
                "coverage_pct": 100.0,
                "accuracy_pct": lr_total_accuracy,
                "n_trades": lr_total_trades,
            },
            {
                "method": "Tick test (continuous)",
                "coverage_pct": 100.0,
                "accuracy_pct": continuous_accuracy,
                "n_trades": total_trades,
            },
            {
                "method": "Tick test (non-zero)",
                "coverage_pct": nonzero_coverage,
                "accuracy_pct": nonzero_accuracy,
                "n_trades": total_nonzero_n,
            },
        ]
    )
    multi_day_tick_summary.write_parquet(summary_path)
    print(f"\nSaved: {summary_path}")

# %% [markdown]
# <a id="table-33-as-a-chart"></a>
#
# ### 将表 3.3 绘制为图表
#
# 应同时阅读每根柱上的两个数值。柱长表示该方法在已分类成交上的准确率；右侧标签表示这些成交占全部成交的比例。若某
# 方法只在容易判断时才给出结果，它可能在较小的分母上获得高分；非零变动 Tick Test 正是这种情况，因此图中会在准确率
# 旁同时标出覆盖率。

# %%
if "multi_day_tick_summary" in globals():
    _s = multi_day_tick_summary.sort("accuracy_pct")
    _methods = _s["method"].to_list()
    _acc = _s["accuracy_pct"].to_list()
    _cov = _s["coverage_pct"].to_list()

    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.barh(_methods, _acc, color=COLORS["blue"], height=0.6)
    for bar, acc, cov in zip(bars, _acc, _cov):
        y = bar.get_y() + bar.get_height() / 2
        ax.text(
            acc - 1.0,
            y,
            f"{acc:.1f}%",
            va="center",
            ha="right",
            color=COLORS["silver"],
            fontweight="bold",
        )
        ax.text(
            101,
            y,
            f"{cov:.0f}% coverage",
            va="center",
            ha="left",
            color=COLORS["neutral"],
            fontsize=9,
        )
    ax.set_xlim(0, 120)
    ax.set_xlabel("Accuracy vs DataBento aggressor labels (%)")
    ax.set_title(
        "Classification accuracy against the venue's aggressor labels, with coverage",
        loc="left",
    )
    ax.spines[["top", "right"]].set_visible(False)
    show_with_alt(
        fig,
        "A horizontal bar chart with one bar per classification method, sorted with the shortest at the bottom. Each bar's length is its accuracy against the venue's aggressor labels as a percentage, labelled inside the bar, with the share of trades that method classified printed as a separate label to the right of it.",
    )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# <a id="what-the-comparison-establishes"></a>
#
# ### 这组比较说明了什么
#
# 这里比较三种方法，需明确它们各自代表什么。交易场所自身的主动方标签记录了哪一方跨越价差，是其他两种方法的评估基准，
# 而不是一种需要评估准确率的方法。Lee-Ready 将成交价与报价中点比较，并在该比较无法判定时回退到 Tick Test。单独
# 使用 Tick Test 时，只依据最近一次价格变动方向。
#
# 上图展示了量化结果，也说明分类中有多少信息来自报价：Lee-Ready 只在报价检验无法判定时才使用 Tick Test；单独评估
# Tick Test，则可以衡量报价信息带来了多少贡献。
#
# <a id="why-lee-ready-works"></a>
#
# ### Lee-Ready 为什么有效
#
# 报价检验把成交价与中间价比较，捕捉了基本市场微观结构：主动买入成交通常发生在卖价
# 或其上方，也就是中间价上方；主动卖出成交通常发生在买价或其下方。
#
# <a id="implementation-notes"></a>
#
# ### 实现说明
#
# 1. **LOB 状态很重要**：每笔成交时都必须维护准确的订单簿状态
# 2. **Tick test 回退**：只在成交价正好等于中间价时使用
# 3. **Zero-tick 处理**：价格不变时保留上一次方向
#
# ---
#
# **参考文献**：Lee & Ready（1991），"Inferring Trade Direction from Intraday Data"
