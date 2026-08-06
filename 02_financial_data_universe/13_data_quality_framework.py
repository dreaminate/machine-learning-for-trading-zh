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
# # 数据质量框架：验证、异常与处置
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
# 以美国股票日频 OHLCV 为例，说明生产数据质量流程的四个支柱：结构验证，包括 OHLC 不变量、
# 缺失值和重复项；异常检测，包括收益率异常、成交量激增和价格停滞；使用 PSI 监控分布漂移；
# 以及摄取卫生，包括缺口、重复项和公司行动识别。全部检查来自
# `ml4t.data.validation` 与 `ml4t.data.anomaly` 模块。
#
# ## 学习目标
# - 运行 `OHLCVValidator` 并解读问题报告。
# - 比较 MAD、Z-score、IQR 在收益率异常检测中的阈值表现。
# - 计算用于漂移监控的 Population Stability Index，并解读各分箱贡献。
# - 识别摄取缺口、重复项和疑似公司行动，并把各环节组合为支持隔离区的数据流程。
#
# ## 对应章节
# 第 2 章 §2.3 数据质量框架。使用清洗后面板的后续内容包括：
# `14_point_in_time_validation` 的双时态卫生、`15_survivorship_bias_detection`
# 与 `17_complete_pipeline`。
#
# ## 前置条件
# - `ML4T_DATA_PATH` 下已有 Quandl/Wiki 美国股票 Parquet；该历史数据集截至 2018-03-27。
# - 可使用 loader `data.load_us_equities`。
# - 已安装 `ml4t.data.validation` 与 `ml4t.data.anomaly`。

# %%
"""数据质量框架：验证、异常检测与处置。"""

import warnings

warnings.filterwarnings("ignore")

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from ml4t.data.anomaly import (
    AnomalyManager,
    PriceStalenessDetector,
    ReturnOutlierDetector,
    VolumeSpikeDetector,
)
from ml4t.data.anomaly.config import (
    AnomalyConfig,
    PriceStalenessConfig,
    ReturnOutlierConfig,
    VolumeSpikeConfig,
)
from ml4t.data.validation import OHLCVValidator

from data import load_us_equities
from utils.paths import get_output_dir

# 库会按股票输出大量 DEBUG 日志，淹没单元结果；将级别提高到 WARNING，使 notebook
# 只显示调用结果。
logging.getLogger("ml4t.data.anomaly").setLevel(logging.WARNING)


def _to_date(value: object) -> object:
    """将 Polars 时间戳标量标准化为 `datetime.date`，便于打印。"""
    return value.date() if hasattr(value, "date") else value


# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值

# %%
OUTPUT_DIR = get_output_dir(2, "quality")

# 从 1962—2018 年 Wiki/Quandl 历史数据集中选择五只大盘股。
# 该时期 Facebook 的标准代码是 FB，而不是 META。
SYMBOLS = ["AAPL", "MSFT", "GOOGL", "NVDA", "FB"]

# %% [markdown]
# ## 读取样本数据
#
# 使用 2018 年以前的 Wiki/Quandl 美国股票面板。验证器和异常检测器可处理任何包含
# `timestamp / open / high / low / close / volume` 的 DataFrame。

# %%
wiki_df = load_us_equities()
print(
    f"US equities loaded: {len(wiki_df):,} rows; "
    f"{wiki_df['timestamp'].min()} → {wiki_df['timestamp'].max()}"
)

datasets = {
    symbol: (
        wiki_df.lazy()
        .filter(pl.col("symbol") == symbol)
        .select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
        .collect()
    )
    for symbol in SYMBOLS
}
missing = [s for s, df in datasets.items() if df.is_empty()]
if missing:
    raise RuntimeError(f"Symbols missing from Wiki/Quandl dataset: {missing}")

per_symbol_rows = pl.DataFrame(
    {"symbol": list(datasets), "rows": [len(df) for df in datasets.values()]}
)
per_symbol_rows

# %% [markdown]
# ---
#
# ## 第 1 部分：OHLC 不变量验证
#
# **OHLC 不变量**是有效市场数据必须满足的数学关系：
#
# | 不变量 | 含义 |
# |-----------------|----------------------|
# | High ≥ Low | 定义要求 |
# | High ≥ Open, Close | high 是区间最大值 |
# | Low ≤ Open, Close | low 是区间最小值 |
# | Prices > 0 | 价格不得为负 |
# | Volume ≥ 0 | 成交量不得为负 |
#
# 违反这些关系通常表示供应商数据错误、传输损坏或复权处理不正确。

# %%
validator = OHLCVValidator(
    check_nulls=True,
    check_price_consistency=True,
    check_negative_prices=True,
    check_negative_volume=True,
    check_duplicate_timestamps=True,
    check_chronological_order=True,
    check_price_staleness=True,
    check_extreme_returns=True,
    max_return_threshold=0.5,  # 标记 |return| > 50%
    staleness_threshold=5,  # 标记连续 5 天以上价格相同
)

validation_summary = pl.DataFrame(
    [
        {
            "symbol": sym,
            "passed": (r := validator.validate(df)).passed,
            "issues": len(r.issues),
            "critical": r.critical_count,
            "errors": r.error_count,
        }
        for sym, df in datasets.items()
    ]
)
validation_summary

# %% [markdown]
# ### 对含已知错误的数据执行验证
#
# 向 AAPL 数据注入三类已知错误，再次运行验证器，检查其识别能力。

# %%
clean_df = datasets["AAPL"]
highs = clean_df["high"].to_numpy().copy()
lows = clean_df["low"].to_numpy().copy()
volumes = clean_df["volume"].to_numpy().copy()
closes = clean_df["close"].to_numpy().copy()

# 错误 1：第 10 至 12 行 high < low
highs[10:13] = lows[10:13] - 1.0
# 错误 2：第 20 行成交量为负
volumes[20] = -1000
# 错误 3：第 30 行收盘价缺失
closes[30] = np.nan

dirty_df = pl.DataFrame(
    {
        "timestamp": clean_df["timestamp"],
        "symbol": clean_df["symbol"],
        "open": clean_df["open"],
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    }
)

dirty_result = validator.validate(dirty_df)
print(f"Validation passed: {dirty_result.passed}")
print(f"Critical: {dirty_result.critical_count}, Errors: {dirty_result.error_count}")

dirty_issues = pl.DataFrame(
    [
        {
            "severity": issue.severity.name,
            "check": issue.check,
            "rows": issue.row_count or 0,
            "message": issue.message,
        }
        for issue in dirty_result.issues
    ]
)
dirty_issues

# %% [markdown]
# ---
#
# ## 第 2 部分：异常检测
#
# 验证用于检查数据是否正确；异常检测则在结构上有效的数据中寻找不寻常模式：
#
# | 检测器 | 识别内容 | 方法 |
# |-----------------------|-------------------------------|------------------------|
# | ReturnOutlierDetector | 闪崩、拆股、拉升 | MAD、Z-score、IQR |
# | VolumeSpikeDetector | 异常交易活动 | 滚动 Z-score |
# | PriceStalenessDetector | 数据中断、低流动性证券 | 连续价格不变 |

# %% [markdown]
# ### ReturnOutlierDetector
#
# 使用三种统计量标记绝对值超过阈值的收益率：**MAD**，即中位数绝对偏差，对极端尾部稳健；
# **Z-score**，基于高斯假设，阈值容易受到厚尾影响；**IQR**，即四分位距，不依赖具体分布。

# %%
sample_df = datasets["AAPL"]
methods = ["mad", "zscore", "iqr"]

method_summary = pl.DataFrame(
    [
        {
            "method": m,
            "anomalies": len(
                ReturnOutlierDetector(
                    config=ReturnOutlierConfig(method=m, threshold=3.0, min_samples=20)
                ).detect(sample_df, symbol="AAPL")
            ),
        }
        for m in methods
    ]
)
method_summary

# %% [markdown]
# 对厚尾收益分布，MAD 在尾部更敏感，因此标记的事件最多。下方 AAPL 序列中最大的“异常”
# 是*真实*事件，包括拆股和财报引发的暴跌，并非数据质量问题。检测器无法自行区分，
# 后续必须由研究人员或运营流程分类。

# %%
mad_anomalies = ReturnOutlierDetector(
    config=ReturnOutlierConfig(method="mad", threshold=3.0, min_samples=20)
).detect(sample_df, symbol="AAPL")

top_mad = pl.DataFrame(
    [
        {
            "date": _to_date(a.timestamp),
            "return_pct": float(a.value),  # `value` 已经是百分数
        }
        for a in sorted(mad_anomalies, key=lambda x: abs(x.value), reverse=True)[:5]
    ]
)
top_mad

# %% [markdown]
# ### VolumeSpikeDetector
#
# 标记滚动窗口成交量 Z-score 超过阈值的观测。

# %%
volume_anomalies = VolumeSpikeDetector(
    config=VolumeSpikeConfig(window=20, threshold=3.0, min_volume=0, min_samples=20)
).detect(sample_df, symbol="AAPL")

top_volume = pl.DataFrame(
    [
        {
            "date": _to_date(a.timestamp),
            "volume": int(a.value),
            "ratio_vs_avg": (
                a.value / a.metadata["average_volume"] if a.metadata.get("average_volume") else None
            ),
        }
        for a in sorted(volume_anomalies, key=lambda x: x.value, reverse=True)[:5]
    ]
)
print(f"Found {len(volume_anomalies)} AAPL volume spikes")
top_volume

# %% [markdown]
# ### PriceStalenessDetector
#
# 标记连续价格完全相同的区间。这通常强烈提示行情源中断或证券流动性不足。

# %%
stale_anomalies = PriceStalenessDetector(
    config=PriceStalenessConfig(max_unchanged_days=3, check_close_only=False)
).detect(sample_df, symbol="AAPL")
print(f"AAPL stale-price periods (≥4 consecutive days): {len(stale_anomalies)}")

# %% [markdown]
# ### AnomalyManager：生产流程
#
# `AnomalyManager` 统一调度三种检测器，并支持跨股票批量分析。

# %%
anomaly_config = AnomalyConfig(
    enabled=True,
    report_severity_threshold="warning",
    return_outliers=ReturnOutlierConfig(method="mad", threshold=3.0),
    volume_spikes=VolumeSpikeConfig(window=20, threshold=3.0),
    price_staleness=PriceStalenessConfig(max_unchanged_days=5),
)
manager = AnomalyManager(config=anomaly_config)
reports = manager.analyze_batch(datasets)

batch_summary = pl.DataFrame(
    [
        {
            "symbol": sym,
            "total_anomalies": len(rep.anomalies),
            "critical": len(rep.get_critical_anomalies()),
        }
        for sym, rep in reports.items()
    ]
)
batch_summary

# %% [markdown]
# ---
#
# ## 第 3 部分：Population Stability Index（PSI）
#
# **PSI** 衡量分布漂移，即近期数据是否仍服从历史基准分布。该指标可用于识别市场状态变化、
# 数据源切换和市场结构变化。
#
# 先将基准序列按十分位分箱，再对当前序列使用相同边界，并计算
#
# $$\mathrm{PSI} = \sum_i (p_i^{\text{current}} - p_i^{\text{baseline}})
# \log \frac{p_i^{\text{current}}}{p_i^{\text{baseline}}}$$
#
# | PSI | 解释 |
# |-----------|---------------------------------|
# | < 0.1 | 无显著变化 |
# | 0.1–0.25 | 中度漂移，需要调查 |
# | > 0.25 | 显著漂移，需要处置 |


# %%
def calculate_psi(
    baseline: pl.Series, current: pl.Series, n_bins: int = 10, epsilon: float = 1e-6
) -> tuple[float, pl.DataFrame]:
    """计算基准分布与当前分布之间的 Population Stability Index。"""
    baseline_clean = baseline.drop_nulls()
    current_clean = current.drop_nulls()

    percentiles = [i * 100 / n_bins for i in range(n_bins + 1)]
    bin_edges = [baseline_clean.quantile(p / 100) for p in percentiles]

    # 确保分箱边界唯一且严格递增
    unique_edges = [bin_edges[0]]
    for edge in bin_edges[1:]:
        if edge <= unique_edges[-1]:
            edge = unique_edges[-1] + epsilon
        unique_edges.append(edge)

    baseline_counts = np.histogram(baseline_clean.to_numpy(), bins=unique_edges)[0]
    current_counts = np.histogram(current_clean.to_numpy(), bins=unique_edges)[0]
    baseline_pct = np.maximum(baseline_counts / len(baseline_clean), epsilon)
    current_pct = np.maximum(current_counts / len(current_clean), epsilon)

    psi_values = (current_pct - baseline_pct) * np.log(current_pct / baseline_pct)
    breakdown = pl.DataFrame(
        {
            "bin": list(range(1, n_bins + 1)),
            "baseline_pct": baseline_pct.round(4),
            "current_pct": current_pct.round(4),
            "psi_contribution": psi_values.round(4),
        }
    )
    return float(np.sum(psi_values)), breakdown


# %%
df = datasets["AAPL"].with_columns((pl.col("close").pct_change() * 100).alias("return_pct"))
midpoint = len(df) // 2
baseline_returns = df["return_pct"][:midpoint]
current_returns = df["return_pct"][midpoint:]

psi_value, psi_breakdown = calculate_psi(baseline_returns, current_returns)
psi_severity = (
    "no significant change"
    if psi_value < 0.1
    else "moderate shift"
    if psi_value < 0.25
    else "significant shift"
)
print(
    f"AAPL daily-return PSI: {psi_value:.4f} ({psi_severity})\n"
    f"Baseline: {_to_date(df['timestamp'][0])} → {_to_date(df['timestamp'][midpoint])}\n"
    f"Current:  {_to_date(df['timestamp'][midpoint])} → {_to_date(df['timestamp'][-1])}"
)
psi_breakdown

# %% [markdown]
# ---
#
# ## 第 4 部分：数据卫生
#
# 除验证与异常检测外，数据摄取卫生还包括缺口检测、去重和公司行动提示。

# %% [markdown]
# ### 缺口检测
#
# 节假日通常产生 3 至 4 个日历日的预期缺口；供应商中断和退市会造成更长缺口。
# 该股票池中唯一超过 5 天的缺口是 9·11 后休市，即 2001-09-11 至 09-17。


# %%
def detect_gaps(df: pl.DataFrame, max_gap_days: int = 5) -> pl.DataFrame:
    """返回与前一时间戳间隔超过 `max_gap_days` 的行。"""
    return (
        df.sort("timestamp")
        .with_columns(
            pl.col("timestamp").diff().dt.total_days().alias("days_since_prev"),
            pl.col("timestamp").shift(1).alias("prev_timestamp"),
        )
        .filter(pl.col("days_since_prev") > max_gap_days)
        .select(["prev_timestamp", "timestamp", "days_since_prev"])
    )


# %%
gap_rows = []
for symbol, df in datasets.items():
    gaps = detect_gaps(df, max_gap_days=5)
    for row in gaps.iter_rows(named=True):
        gap_rows.append(
            {
                "symbol": symbol,
                "prev_date": _to_date(row["prev_timestamp"]),
                "next_date": _to_date(row["timestamp"]),
                "days": int(row["days_since_prev"]),
            }
        )
gap_table = (
    pl.DataFrame(gap_rows)
    if gap_rows
    else pl.DataFrame({"symbol": [], "prev_date": [], "next_date": [], "days": []})
)
gap_table

# %% [markdown]
# ### 去重
#
# 供应商在增量更新中重新发送重叠日期区间时会产生重复项。选择 `keep="first"` 还是
# `keep="last"`，取决于更信任原始行情还是后续修正。

# %%
sample = datasets["AAPL"].head(100)
df_with_dups = pl.concat([sample, sample.head(10)]).sort("timestamp")
print(
    f"Original: {len(df_with_dups)} rows; keep first: "
    f"{df_with_dups.unique(subset=['timestamp'], keep='first').shape[0]} rows; "
    f"keep last: {df_with_dups.unique(subset=['timestamp'], keep='last').shape[0]} rows"
)

# %% [markdown]
# ### 公司行动识别
#
# 拆股、反向拆股和大额特别分红会产生超过下方 25% 阈值的隔夜收益。本例 Wiki/Quandl
# 面板*未做拆股复权*，因此 AAPL 的四次拆股，即 1987-06-16 2:1、2000-06-21 2:1、
# 2005-02-28 2:1、2014-06-09 7:1，以及 GOOGL 在 2014-04-03 的 Class C 股票分配，
# 都会被标记。


# %%
def detect_corporate_actions(df: pl.DataFrame, threshold: float = 0.25) -> pl.DataFrame:
    """标记绝对值超过 `threshold` 的隔夜收益。"""
    return (
        df.with_columns(pl.col("close").shift(1).alias("prev_close"))
        .with_columns(((pl.col("open") / pl.col("prev_close")) - 1).alias("overnight_return"))
        .filter(pl.col("overnight_return").abs() > threshold)
        .select(["timestamp", "prev_close", "open", "overnight_return"])
    )


# %%
events_rows = []
for symbol, df in datasets.items():
    for row in detect_corporate_actions(df, threshold=0.25).iter_rows(named=True):
        events_rows.append(
            {
                "symbol": symbol,
                "date": _to_date(row["timestamp"]),
                "prev_close": round(row["prev_close"], 2),
                "open": round(row["open"], 2),
                "overnight_pct": round(row["overnight_return"] * 100, 1),
            }
        )
events_table = pl.DataFrame(events_rows)
print(f"Potential corporate-action events across {len(datasets)} symbols: {len(events_table)}")
events_table.head(10)

# %% [markdown]
# ---
#
# ## 第 5 部分：生产数据质量流程
#
# 组合验证、异常检测与去重，并把严重失败数据路由到隔离区。


# %%
def quality_check_pipeline(
    df: pl.DataFrame,
    symbol: str,
    quarantine_dir: Path,
    anomaly_cfg: AnomalyConfig | None = None,
) -> tuple[pl.DataFrame, dict]:
    """依次执行验证、异常检测和去重；发现严重问题时写入隔离区。"""
    results: dict = {
        "symbol": symbol,
        "timestamp": datetime.now().isoformat(),
        "input_rows": len(df),
        "actions": [],
    }

    validation = OHLCVValidator().validate(df)
    results["validation_issues"] = len(validation.issues)
    results["actions"].append(
        f"{'PASS' if validation.passed else 'FAIL'} Validation: {len(validation.issues)} issues"
    )

    if not validation.passed:
        critical = [i for i in validation.issues if i.severity.value == "critical"]
        if critical:
            quarantine_dir.mkdir(parents=True, exist_ok=True)
            path = quarantine_dir / f"{symbol}_{datetime.now():%Y%m%d_%H%M%S}.parquet"
            df.write_parquet(path)
            results["actions"].append(f"QUARANTINED: {path.name}")

    mgr = AnomalyManager(config=anomaly_cfg) if anomaly_cfg else AnomalyManager()
    report = mgr.analyze(df, symbol)
    results["anomaly_count"] = len(report.anomalies)
    results["actions"].append(f"Anomalies: {len(report.anomalies)}")

    duplicates = len(df) - df["timestamp"].n_unique()
    if duplicates > 0:
        df = df.unique(subset=["timestamp"], keep="last")
        results["actions"].append(f"Removed {duplicates} duplicates")

    results["output_rows"] = len(df)
    results["status"] = (
        "PASS" if validation.passed and not report.get_critical_anomalies() else "REVIEW"
    )
    return df, results


# %%
quarantine_dir = OUTPUT_DIR / "quarantine"
pipeline_rows = []
for symbol, df in datasets.items():
    _, result = quality_check_pipeline(df, symbol, quarantine_dir, anomaly_config)
    pipeline_rows.append(
        {
            "symbol": symbol,
            "status": result["status"],
            "input_rows": result["input_rows"],
            "output_rows": result["output_rows"],
            "validation_issues": result["validation_issues"],
            "anomalies": result["anomaly_count"],
        }
    )
pipeline_summary = pl.DataFrame(pipeline_rows)
pipeline_summary

# %% [markdown]
# ---
#
# ## 要点
#
# 以下结果概括了 Wiki/Quandl 历史面板中五只大盘股 AAPL、MSFT、GOOGL、NVDA、FB 的
# 数据质量流程表现，样本覆盖 1962 年 1 月至 2018 年 3 月。
#
# ### 定量结果
# - **结构验证**：五只股票均通过 `OHLCVValidator`，只有 `extreme_returns` 警告；
#   该警告对应的正是下方公司行动检测器标记的大幅价格变化。
# - **合成错误检测**：向 AAPL 注入 `high < low`、负成交量和缺失收盘价后，验证器返回
#   `passed=False`，包含 4 个 error、0 个 critical、1 个 warning，全部错误均被识别。
# - **收益异常检测方法差异（AAPL，阈值 3.0）**：MAD 标记 336 个事件，Z-score 83 个，
#   IQR 69 个。AAPL 收益率具有厚尾，MAD 对尾部最敏感；最大的 MAD 事件包括四次 AAPL
#   拆股和 2000-09-29 财报引发的暴跌。
# - **成交量激增**：阈值 3.0 下，AAPL 共 180 个事件；最大事件为 2014-09-09，约为
#   20 日均值的 3.2 倍，当天是 iPhone 6 发布前夕。
# - **价格停滞**：AAPL 没有此类事件，说明该股票的历史面板较为整洁。
# - **PSI（AAPL 日收益率，前后两半样本）**：0.118，属于中度漂移。基准期为
#   1980-12-12 至 1999-07-21，当前期为 1999-07-21 至 2018-03-27；两段样本的状态变化
#   可被识别，但并不极端。
# - **数据卫生**：唯一超过 5 天的缺口是 9·11 后纽交所从 2001-09-10 至 09-17 的休市，
#   出现在当时已上市的 AAPL、MSFT、NVDA；GOOGL 和 FB 上市较晚。公司行动检测器在
#   25% 阈值下共标记 27 个事件，主要是 AAPL、MSFT、NVDA 拆股，以及 GOOGL 在
#   2014-04-03 的 Class C 股票分配。
#
# ### 实务含义
# - **预复权很重要**：未复权历史面板会使异常检测器在真实公司行动上触发。可以在上游复权，
#   也可以维护公司行动白名单，流程在隔离数据前先查询白名单。
# - **厚尾收益优先考虑 MAD**：MAD 的尾部敏感度是有价值的，但运营人员必须逐个分类事件，
#   不能只依赖单一自动阈值。
# - **PSI 是告警指标，不是分类器**：两个各约 19 年的样本区间出现中度漂移并不意外。
#   PSI 在 30 日滚动尺度上更有价值，因为市场状态变化能更快显现。
#
# **下一步**：`14_point_in_time_validation` 将在这些结构检查之上加入双时态查询的时间维度。
