"""数据加载使用的数据质量与筛选工具。

本模块集中提供以下功能：
- 覆盖范围汇总，包括记录数、标的数与日期区间；
- OHLC 不变量检查；
- 空值率分析；
- 时间序列缺口识别；
- 测试模式下的标的子集抽取。

用法：
    >>> from utils.data_quality import describe_coverage, check_ohlc_invariants
    >>> coverage = describe_coverage(df, time_col="timestamp", asset_col="symbol")
    >>> invariants = check_ohlc_invariants(df)
"""

from __future__ import annotations

import random
from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Sequence


def apply_max_symbols(
    data: pl.DataFrame | pl.LazyFrame,
    max_symbols: int,
    symbol_col: str = "symbol",
    seed: int = 42,
) -> pl.DataFrame | pl.LazyFrame:
    """将数据限制为随机标的子集，供快速路径测试使用。

    使用固定 seed 抽取可复现的标的样本。若 ``max_symbols <= 0`` 或不小于
    标的总数，则原样返回数据。
    """
    if max_symbols <= 0:
        return data

    if isinstance(data, pl.LazyFrame):
        all_symbols = data.select(pl.col(symbol_col).unique()).collect()[symbol_col].to_list()
    else:
        all_symbols = data[symbol_col].unique().to_list()

    if max_symbols >= len(all_symbols):
        return data

    rng = random.Random(seed)
    selected = rng.sample(sorted(all_symbols), max_symbols)
    return data.filter(pl.col(symbol_col).is_in(selected))


def describe_coverage(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    asset_col: str = "symbol",
) -> dict:
    """返回数据集覆盖范围汇总。

    参数：
        df: 包含时间与资产字段的 DataFrame。
        time_col: timestamp 或日期字段名。
        asset_col: 资产标识字段名。

    返回：
        包含 rows、assets、time_min、time_max、unique_times 的字典。
    """
    return {
        "rows": df.height,
        "assets": df[asset_col].n_unique() if asset_col in df.columns else 0,
        "time_min": df[time_col].min(),
        "time_max": df[time_col].max(),
        "unique_times": df[time_col].n_unique(),
    }


def print_coverage(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    asset_col: str = "symbol",
    dataset_name: str = "Dataset",
) -> None:
    """按格式输出覆盖范围汇总。"""
    cov = describe_coverage(df, time_col, asset_col)
    print(f"=== {dataset_name} Coverage ===")
    print(f"  Rows: {cov['rows']:,}")
    print(f"  Assets: {cov['assets']:,}")
    print(f"  Time range: {cov['time_min']} to {cov['time_max']}")
    print(f"  Unique times: {cov['unique_times']:,}")


def check_ohlc_invariants(
    df: pl.DataFrame,
    open_col: str = "open",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    volume_col: str = "volume",
) -> pl.DataFrame:
    """检查 OHLC 数据质量不变量。

    校验项目：
    - high >= low
    - high >= open
    - high >= close
    - low <= open
    - low <= close
    - 若存在 volume 字段，则 volume >= 0。

    每项检查只使用相关字段均非空的记录，避免空值比较扭曲百分比。TAQ 数据尤其需要
    这一处理，因为无成交 bar 的成交字段可能为空。

    参数：
        df: 包含 OHLC 字段的 DataFrame。
        open_col, high_col, low_col, close_col: 对应 OHLC 的字段名。
        volume_col: 可选成交量字段名。

    返回：
        包含检查名称与 valid_pct 字段的 DataFrame。
    """
    results = []
    total_rows = df.height
    cols = set(df.columns)

    def _check_invariant(name: str, condition: pl.Expr, required_cols: list[str]) -> None:
        """在所有必需字段均非空的记录上检查一项不变量。"""
        # 仅保留全部必需字段均非空的记录
        not_null_filter = pl.all_horizontal([pl.col(c).is_not_null() for c in required_cols])
        applicable = df.filter(not_null_filter)
        n_applicable = applicable.height

        if n_applicable == 0:
            return  # 没有适用记录时跳过

        valid_pct = applicable.select(condition.mean()).item() * 100
        results.append(
            {
                "check": name,
                "valid_pct": valid_pct,
                "applicable_rows": n_applicable,
                "total_rows": total_rows,
            }
        )

    # 定义各项检查及其必需字段
    if {high_col, low_col}.issubset(cols):
        _check_invariant(
            "high_gte_low",
            pl.col(high_col) >= pl.col(low_col),
            [high_col, low_col],
        )

    if {high_col, open_col}.issubset(cols):
        _check_invariant(
            "high_gte_open",
            pl.col(high_col) >= pl.col(open_col),
            [high_col, open_col],
        )

    if {high_col, close_col}.issubset(cols):
        _check_invariant(
            "high_gte_close",
            pl.col(high_col) >= pl.col(close_col),
            [high_col, close_col],
        )

    if {low_col, open_col}.issubset(cols):
        _check_invariant(
            "low_lte_open",
            pl.col(low_col) <= pl.col(open_col),
            [low_col, open_col],
        )

    if {low_col, close_col}.issubset(cols):
        _check_invariant(
            "low_lte_close",
            pl.col(low_col) <= pl.col(close_col),
            [low_col, close_col],
        )

    if volume_col in cols:
        _check_invariant(
            "volume_non_negative",
            pl.col(volume_col) >= 0,
            [volume_col],
        )

    if not results:
        return pl.DataFrame({"check": [], "valid_pct": [], "applicable_rows": [], "total_rows": []})

    return pl.DataFrame(results)


def print_ohlc_invariants(
    df: pl.DataFrame,
    open_col: str = "open",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    volume_col: str = "volume",
    show_coverage: bool = False,
) -> None:
    """输出 OHLC 不变量检查结果。

    参数：
        show_coverage: 为 True 时显示各项检查覆盖的记录数。
    """
    result = check_ohlc_invariants(df, open_col, high_col, low_col, close_col, volume_col)
    print("=== OHLC Invariants ===")
    for row in result.iter_rows(named=True):
        status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
        coverage = ""
        if show_coverage and row["applicable_rows"] < row["total_rows"]:
            coverage = f" ({row['applicable_rows']:,}/{row['total_rows']:,} rows)"
        print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%{coverage}")


def null_rate(
    df: pl.DataFrame,
    cols: Sequence[str] | None = None,
) -> pl.DataFrame:
    """计算指定字段的空值率。

    参数：
        df: 待分析 DataFrame。
        cols: 待检查字段；默认检查全部字段。

    返回：
        包含字段名与 null_pct 的 DataFrame。
    """
    if cols is None:
        cols = df.columns
    else:
        cols = [c for c in cols if c in df.columns]

    if not cols:
        return pl.DataFrame({"column": [], "null_pct": []})

    rates = df.select([pl.col(c).is_null().mean().alias(c) for c in cols])

    return pl.DataFrame(
        {
            "column": list(rates.columns),
            "null_pct": [rates[col].item() * 100 for col in rates.columns],
        }
    )


def print_null_rates(
    df: pl.DataFrame,
    cols: Sequence[str] | None = None,
    threshold: float = 0.0,
) -> None:
    """输出空值率超过阈值的字段。

    参数：
        df: 待分析 DataFrame。
        cols: 待检查字段；默认检查全部字段。
        threshold: 仅输出 ``null_pct > threshold`` 的字段。
    """
    result = null_rate(df, cols)
    result = result.filter(pl.col("null_pct") > threshold)
    print("=== Null Rates ===")
    if result.height == 0:
        print("  No nulls detected")
    else:
        for row in result.iter_rows(named=True):
            print(f"  {row['column']}: {row['null_pct']:.2f}%")


def gap_summary(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    group_col: str | None = "symbol",
    expected_delta: timedelta | None = None,
) -> pl.DataFrame:
    """识别时间序列数据中的时间缺口。

    参数：
        df: 时间序列 DataFrame。
        time_col: timestamp 字段名。
        group_col: 分组字段，例如 symbol；None 表示不分组。
        expected_delta: 相邻记录的预期时间间隔，例如 ``timedelta(hours=1)``。

    返回：
        分组时返回逐组缺口统计，否则返回整体统计。
    """
    df_sorted = df.sort([group_col, time_col] if group_col else [time_col])

    # 计算时间差
    if group_col:
        df_gaps = df_sorted.with_columns(pl.col(time_col).diff().over(group_col).alias("time_diff"))
    else:
        df_gaps = df_sorted.with_columns(pl.col(time_col).diff().alias("time_diff"))

    # 提供 expected_delta 时，只保留超过预期间隔的缺口
    if expected_delta is not None:
        df_gaps = df_gaps.filter(
            (pl.col("time_diff") > expected_delta) | pl.col("time_diff").is_null()
        )

    # 聚合统计
    if group_col:
        return (
            df_gaps.filter(pl.col("time_diff").is_not_null())
            .group_by(group_col)
            .agg(
                pl.len().alias("gap_count"),
                pl.col("time_diff").max().alias("max_gap"),
            )
            .sort(group_col)
        )
    else:
        gaps = df_gaps.filter(pl.col("time_diff").is_not_null())
        if gaps.height == 0:
            return pl.DataFrame({"gap_count": [0], "max_gap": [None]})
        return pl.DataFrame(
            {
                "gap_count": [gaps.height],
                "max_gap": [gaps["time_diff"].max()],
            }
        )


def per_asset_stats(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    asset_col: str = "symbol",
    price_col: str = "close",
    volume_col: str | None = "volume",
) -> pl.DataFrame:
    """计算逐资产汇总统计量。

    参数：
        df: 时间序列 DataFrame。
        time_col: timestamp 字段名。
        asset_col: 资产标识字段名。
        price_col: 用于计算均值的价格字段。
        volume_col: 可选成交量字段。

    返回：
        包含各资产 rows、start、end、avg_price 的 DataFrame。
    """
    aggs = [
        pl.len().alias("rows"),
        pl.col(time_col).min().alias("start"),
        pl.col(time_col).max().alias("end"),
        pl.col(price_col).mean().alias("avg_price"),
    ]

    if volume_col and volume_col in df.columns:
        aggs.append(pl.col(volume_col).mean().alias("avg_volume"))

    return df.group_by(asset_col).agg(aggs).sort(asset_col)


# ---------------------------------------------------------------------------
# 建模流水线质量闸门
# ---------------------------------------------------------------------------


def validate_prices(
    df: pl.DataFrame,
    price_cols: Sequence[str] = ("open", "high", "low", "close"),
    asset_col: str = "symbol",
    time_col: str = "timestamp",
) -> list[str]:
    """检查价格字段中的负值、无穷值与 NaN。

    返回 warning/error 字符串列表；空列表表示全部通过。
    """
    issues: list[str] = []
    cols_present = [c for c in price_cols if c in df.columns]

    for col in cols_present:
        n_neg = df.filter(pl.col(col) < 0).height
        n_inf = df.filter(pl.col(col).is_infinite()).height
        n_nan = df.filter(pl.col(col).is_nan()).height

        if n_neg > 0:
            # 显示存在负价格的资产
            neg_assets = df.filter(pl.col(col) < 0).select(asset_col).unique().to_series().to_list()
            issues.append(
                f"CRITICAL: {col} has {n_neg} negative values "
                f"(assets: {neg_assets[:5]}{'...' if len(neg_assets) > 5 else ''})"
            )
        if n_inf > 0:
            issues.append(f"CRITICAL: {col} has {n_inf} infinite values")
        if n_nan > 0:
            issues.append(f"WARNING: {col} has {n_nan} NaN values")

    return issues


def validate_labels(
    df: pl.DataFrame,
    label_col: str,
    max_abs_return: float = 0.5,
) -> list[str]:
    """检查前瞻收益标签的数据质量问题。

    参数：
        df: 包含标签字段的 DataFrame。
        label_col: 前瞻收益字段名。
        max_abs_return: 合理的最大绝对收益，例如 0.5 表示 50%。

    返回 warning/error 字符串列表。
    """
    issues: list[str] = []
    vals = df[label_col].drop_nulls()

    n_inf = vals.filter(vals.is_infinite()).len()
    n_nan = vals.filter(vals.is_nan()).len()
    n_extreme = vals.filter(vals.abs() > max_abs_return).len()
    n_total = vals.len()

    if n_inf > 0:
        issues.append(f"CRITICAL: {label_col} has {n_inf} infinite values")
    if n_nan > 0:
        issues.append(f"CRITICAL: {label_col} has {n_nan} NaN values")
    if n_extreme > 0:
        pct = n_extreme / n_total * 100
        issues.append(
            f"WARNING: {label_col} has {n_extreme} values with |ret| > {max_abs_return:.0%} "
            f"({pct:.2f}% of {n_total:,} rows)"
        )

    return issues


def validate_features(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    max_abs_value: float = 1e6,
) -> list[str]:
    """检查特征字段中的无穷值、全空字段与极端值。

    参数：
        df: 包含特征字段的 DataFrame。
        feature_cols: 待校验特征字段名列表。
        max_abs_value: 标记极端值的阈值。

    返回 warning/error 字符串列表。
    """
    issues: list[str] = []
    n_rows = df.height

    inf_cols = []
    null_cols = []
    extreme_cols = []

    for col in feature_cols:
        if col not in df.columns:
            continue

        series = df[col]
        n_null = series.null_count()
        non_null = series.drop_nulls()

        if n_null == n_rows:
            null_cols.append(col)
            continue

        if non_null.len() > 0:
            n_inf = non_null.filter(non_null.is_infinite()).len()
            if n_inf > 0:
                inf_cols.append((col, n_inf))

            n_extreme = non_null.filter(non_null.abs() > max_abs_value).len()
            if n_extreme > 0:
                extreme_cols.append((col, n_extreme))

    if inf_cols:
        details = ", ".join(f"{c}({n})" for c, n in inf_cols[:10])
        issues.append(f"CRITICAL: {len(inf_cols)} features have infinite values: {details}")

    if null_cols:
        issues.append(
            f"WARNING: {len(null_cols)} features are entirely null: "
            f"{null_cols[:10]}{'...' if len(null_cols) > 10 else ''}"
        )

    if extreme_cols:
        details = ", ".join(f"{c}({n})" for c, n in extreme_cols[:10])
        issues.append(
            f"WARNING: {len(extreme_cols)} features have values |x| > {max_abs_value:.0e}: {details}"
        )

    return issues


def validate_modeling_inputs(
    features_df: pl.DataFrame,
    label_df: pl.DataFrame,
    feature_cols: Sequence[str],
    label_col: str,
    join_cols: Sequence[str] = ("timestamp", "symbol"),
    price_cols: Sequence[str] = (),
    asset_col: str = "symbol",
    max_abs_return: float = 0.5,
    max_abs_feature: float = 1e6,
    fail_on_critical: bool = True,
) -> dict:
    """建模前运行全部数据质量检查。

    这是数据准备（标签与特征）和模型训练之间的质量闸门，应在评估 notebook
    开始处调用。

    参数：
        features_df: 特征 DataFrame。
        label_df: 包含前瞻收益的标签 DataFrame。
        feature_cols: 待校验特征字段名。
        label_col: 前瞻收益字段名。
        join_cols: 连接特征与标签使用的字段。
        price_cols: 若 features_df 中存在，则检查这些价格字段。
        asset_col: 资产标识字段名。
        max_abs_return: 标签合理的最大绝对收益。
        max_abs_feature: 特征合理的最大绝对值。
        fail_on_critical: 为 True 时，发现 CRITICAL 问题即抛出 ValueError。

    返回：
        包含 ``issues`` 字符串列表、``n_critical``、``n_warning`` 的字典。

    异常：
        ValueError: ``fail_on_critical=True`` 且存在 CRITICAL 问题时抛出。
    """
    all_issues: list[str] = []

    # 1. 若存在价格字段，则执行价格检查
    if price_cols:
        all_issues.extend(validate_prices(features_df, price_cols, asset_col=asset_col))

    # 2. 标签检查
    all_issues.extend(validate_labels(label_df, label_col, max_abs_return))

    # 3. 特征检查
    all_issues.extend(validate_features(features_df, feature_cols, max_abs_feature))

    # 汇总结果
    n_critical = sum(1 for i in all_issues if i.startswith("CRITICAL"))
    n_warning = sum(1 for i in all_issues if i.startswith("WARNING"))

    # 输出结果
    if all_issues:
        print(f"Data Quality Gate: {n_critical} CRITICAL, {n_warning} WARNING")
        for issue in all_issues:
            marker = "[X]" if issue.startswith("CRITICAL") else "[!]"
            print(f"  {marker} {issue}")
    else:
        print("Data Quality Gate: ALL CLEAR")

    result = {
        "issues": all_issues,
        "n_critical": n_critical,
        "n_warning": n_warning,
    }

    if fail_on_critical and n_critical > 0:
        raise ValueError(
            f"Data quality gate FAILED: {n_critical} critical issues. "
            f"Fix upstream data before modeling."
        )

    return result
