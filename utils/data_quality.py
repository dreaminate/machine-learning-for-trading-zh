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

from datetime import timedelta
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Sequence


def top_entities(
    data: pl.DataFrame | pl.LazyFrame,
    max_entities: int,
    entity_col: str = "symbol",
) -> list:
    """取行数最多的 ``max_entities`` 个实体，并列时按名称排序。

    **这是缩减面板实体轴的唯一规则**。测试和测试数据路径中的所有缩减，
    无论来自加载函数还是建模辅助函数，都必须使用它。两个调用方将相同面板缩减到相同大小时，
    必须得到相同标的池，否则衡量的就不是同一项研究：
    只有一方选中的标的在另一方没有特征，代码虽然正常运行，结果却是错误的。

    规则统一之前，对 nasdaq100_microstructure 的 CI 测试数据实测发现：
    ``02_labels`` 和 ``03_financial_features`` 经加载函数缩减为
    {AAPL, AMD, CMCSA, CSCO, SIRI}，这是固定种子的随机样本；
    ``04_model_based_features`` 却选取观测最多的五个标的，
    得到 {AAPL, AMD, AMZN, FB, TSLA}。
    因此，标签和金融特征覆盖的五个标的中，有三个完全没有时序特征。

    这些面板的行数很容易并列：十二个测试标的中，有五个恰好都是 136,140 根 K 线。
    按数据框原有顺序打破并列，在不同运行或调用方之间并不稳定，
    因此以实体名称作为第二排序键。

    生产运行传入 0，永远不会执行到这里。
    """
    counts = (
        data.lazy()
        .group_by(entity_col)
        .len()
        .sort(["len", entity_col], descending=[True, False])
        .head(max_entities)
        .collect()
    )
    return counts[entity_col].to_list()


def apply_max_symbols(
    data: pl.DataFrame | pl.LazyFrame,
    max_symbols: int,
    symbol_col: str = "symbol",
) -> pl.DataFrame | pl.LazyFrame:
    """将数据限制为观测最多的 ``max_symbols`` 个标的，用于快速测试。

    这是加载端调用 :func:`top_entities` 的入口；``utils.modeling``
    从建模端调用同一规则。此前的做法是对排序后的标的列表进行固定种子的随机抽样，
    与按观测数缩减的其他调用方不一致，而且底层标的集合变化时，抽样结果也会变化。

    max_symbols <= 0 时原样返回数据。
    """
    if max_symbols <= 0:
        return data

    selected = top_entities(data, max_symbols, symbol_col)
    # implode：直接对相同数据类型的 Series 使用 is_in 会产生歧义，Polars 已弃用这种方式；
    # 此处要表达的是某值是否属于该值集合。
    return data.filter(pl.col(symbol_col).is_in(pl.Series(symbol_col, selected).implode()))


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


# 复权价格面板对每个 OHLC 字段分别应用同一累积比例，四次乘法的舍入结果并不相同。
# 因此，最高价确实等于收盘价的 K 线会保存为两个相差一两个低位的 float64 值；
# 严格的 `high >= close` 会将其误报为违反不变量。
# 在 02_financial_data_universe/03_etfs_eda 的 ETF 面板中实测，470,662 行中有 760 行出现这一情况，
# 最大偏差为收盘价的 2.01e-16，而 float64 的 epsilon 为 2.22e-16。
#
# 采用相对容差，是因为同一面板的收盘价从 5.60 到 862.50 不等：
# 固定绝对 epsilon 在一端会粗两个数量级，在另一端又过细。
# 四倍 epsilon 可覆盖两个独立舍入乘积约 1 ulp 的差异，并留有余量；
# 它仍比真实数据缺陷造成的最小偏差低约 11 个数量级：
# 一根价格为 100 美元的 K 线若差一美分，相对偏差就是 1e-4。
OHLC_RELATIVE_TOLERANCE = 4 * 2.220446049250313e-16


def check_ohlc_invariants(
    df: pl.DataFrame,
    open_col: str = "open",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    volume_col: str = "volume",
    rtol: float = OHLC_RELATIVE_TOLERANCE,
) -> pl.DataFrame:
    """检查 OHLC 数据质量不变量。

    校验项目：
    - high >= low
    - high >= open
    - high >= close
    - low <= open
    - low <= close
    - volume >= 0，如果存在 volume 列

    大小关系比较并非精确比较，每一项都允许与比较量大小成比例的容差。
    这是因为复权价格面板可能将最高价确实等于收盘价的 K 线，存为两个略有差异的 float64 值：
    累积复权比例分别应用于各字段，所得乘积的舍入结果并不相同。
    严格比较会把这些实际上没有违反不变量的 K 线报告为违规。
    ``volume >= 0`` 仍保持精确比较，因为零不需要允许舍入邻域。

    每项检查只考虑所有相关列均非空的行，避免空值比较扭曲百分比。
    对没有成交的 K 线可能具有空成交列的 TAQ 数据，这一点很重要。

    参数：
        df: 包含 OHLC 列的 DataFrame。
        open_col, high_col, low_col, close_col: OHLC 列名。
        volume_col: 成交量列名，可选。
        rtol: 大小关系比较的相对容差。默认值 ``OHLC_RELATIVE_TOLERANCE``
            只容许 float64 复权噪声，不容许真实数据缺陷产生的差异。
            传入 0.0 可进行精确比较。

    返回：
        包含检查名称和 valid_pct 列的 DataFrame。
    """
    results = []
    total_rows = df.height
    cols = set(df.columns)

    def _at_least(greater: str, lesser: str) -> pl.Expr:
        """判断 ``greater >= lesser``，允许按二者数量级缩放的 ``rtol`` 容差。"""
        slack = rtol * pl.max_horizontal(pl.col(greater).abs(), pl.col(lesser).abs())
        return pl.col(greater) >= pl.col(lesser) - slack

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
            _at_least(high_col, low_col),
            [high_col, low_col],
        )

    if {high_col, open_col}.issubset(cols):
        _check_invariant(
            "high_gte_open",
            _at_least(high_col, open_col),
            [high_col, open_col],
        )

    if {high_col, close_col}.issubset(cols):
        _check_invariant(
            "high_gte_close",
            _at_least(high_col, close_col),
            [high_col, close_col],
        )

    if {low_col, open_col}.issubset(cols):
        _check_invariant(
            "low_lte_open",
            _at_least(open_col, low_col),
            [low_col, open_col],
        )

    if {low_col, close_col}.issubset(cols):
        _check_invariant(
            "low_lte_close",
            _at_least(close_col, low_col),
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

    返回警告/错误字符串列表；空列表表示全部通过。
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

    返回警告/错误字符串列表。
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
    allow_missing: bool = False,
) -> list[str]:
    """检查特征列中的无穷值、缺失值和极端值。

    这里将 NaN 视为缺失，而非数字。Polars 将 ``NaN > x`` 计算为 True；
    因此，若特征开头保留了各滚动窗口的预热区间，就会被误报为包含超过
    ``max_abs_value`` 的值：30 个品种、每个 252 个交易时段的预热区间，
    曾使上界远低于十的 Shannon 熵被报告为包含 7,560 个极端值。
    反过来也一样重要：整列都是 NaN 时完全没有有效值，却曾被报告为既不缺失，也不极端。

    ``feature_cols`` 指定的列若不在 ``df`` 中，就会抛出异常。
    检查找不到要检查的对象，并不代表通过，绝不能报告成功：
    曾有调用用一个数据框的列名检查另一个数据框，跳过了传入的全部 22 列，
    却报告面板没有问题。``feature_cols`` 为空时也因同样原因失败。
    若调用方确实持有超集，例如列列表跨越多个产物、逐个产物检查，
    可传入 ``allow_missing=True``，此时缺失列名会作为警告报告。

    参数：
        df: 包含特征列的 DataFrame。
        feature_cols: 待校验的特征列名列表。
        max_abs_value: 标记极端值的阈值。
        allow_missing: 对 ``df`` 中不存在的列报告警告，而不抛出异常；默认拒绝此类列。

    返回警告/错误字符串列表。

    异常：
        ValueError: ``feature_cols`` 为空时，或 ``allow_missing`` 为 False
            且指定了 ``df`` 中不存在的列时抛出。
    """
    issues: list[str] = []

    if not feature_cols:
        raise ValueError(
            "validate_features was given no columns to check. A gate over nothing "
            "reports success without reading a value; pass the columns the frame "
            "carries, or do not call the gate."
        )

    missing = [col for col in feature_cols if col not in df.columns]
    if missing and not allow_missing:
        raise ValueError(
            f"validate_features cannot find {len(missing)} of the {len(feature_cols)} "
            f"columns it was asked to check: {missing[:10]}"
            f"{'...' if len(missing) > 10 else ''}. The frame carries "
            f"{len(df.columns)} columns. Pass the frame these names come from, or "
            f"allow_missing=True if the list deliberately spans several frames."
        )
    if missing:
        issues.append(
            f"WARNING: {len(missing)} of {len(feature_cols)} columns are not in the frame "
            f"and were not checked: {missing[:10]}{'...' if len(missing) > 10 else ''}"
        )

    inf_cols = []
    absent_cols = []
    extreme_cols = []

    for col in feature_cols:
        if col not in df.columns:
            continue

        present = df[col].drop_nulls()
        is_float = present.dtype.is_float()
        if is_float:
            present = present.filter(present.is_not_nan())

        if present.len() == 0:
            absent_cols.append(col)
            continue

        if is_float:
            n_inf = present.filter(present.is_infinite()).len()
            if n_inf > 0:
                inf_cols.append((col, n_inf))
            # 三种情况分别报告，因此无穷值不会同时计入数值过大的有限值中。
            present = present.filter(present.is_finite())

        n_extreme = present.filter(present.abs() > max_abs_value).len()
        if n_extreme > 0:
            extreme_cols.append((col, n_extreme))

    if inf_cols:
        details = ", ".join(f"{c}({n})" for c, n in inf_cols[:10])
        issues.append(f"CRITICAL: {len(inf_cols)} features have infinite values: {details}")

    if absent_cols:
        issues.append(
            f"WARNING: {len(absent_cols)} features carry no value, null or NaN throughout: "
            f"{absent_cols[:10]}{'...' if len(absent_cols) > 10 else ''}"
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
    allow_missing_features: bool = False,
) -> dict:
    """在建模之前运行全部数据质量检查。

    这是数据准备（标签与特征）到模型训练之间的检查关口。
    应在评估 Notebook 开始时调用。

    参数：
        features_df: 特征 DataFrame。
        label_df: 包含前瞻收益的标签 DataFrame。
        feature_cols: 待校验的特征列名。
        label_col: 前瞻收益列名。
        join_cols: 连接特征与标签所用的列。
        price_cols: 待检查的价格列，如果 features_df 包含这些列。
        asset_col: 资产标识列名。
        max_abs_return: 标签合理的最大绝对收益。
        max_abs_feature: 合理的最大特征绝对值。
        fail_on_critical: 为 True 时，遇到 CRITICAL 问题抛出 ValueError。
        allow_missing_features: 传给 ``validate_features``。
            默认拒绝 ``features_df`` 中不存在的特征列，
            否则检查会跳过该列，却仍报告面板没有问题。

    返回：
        包含 'issues'（字符串列表）、'n_critical' 和 'n_warning' 的字典。

    异常：
        ValueError: fail_on_critical=True 且发现任何 CRITICAL 问题时，
            或 ``feature_cols`` 指定了 ``features_df`` 中不存在的列时抛出。
    """
    all_issues: list[str] = []

    # 1. 若存在价格字段，则执行价格检查
    if price_cols:
        all_issues.extend(validate_prices(features_df, price_cols, asset_col=asset_col))

    # 2. 标签检查
    all_issues.extend(validate_labels(label_df, label_col, max_abs_return))

    # 3. 特征检查
    all_issues.extend(
        validate_features(
            features_df,
            feature_cols,
            max_abs_feature,
            allow_missing=allow_missing_features,
        )
    )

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
