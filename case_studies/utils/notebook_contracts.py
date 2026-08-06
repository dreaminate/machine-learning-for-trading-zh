from __future__ import annotations

import polars as pl

# 从所有回测 sweep 中排除的模型族；其预测结果没有 y_score 列
_BACKTEST_EXCLUDED_FAMILIES: set[str] = {"causal_dml"}


def excluded_families(case_study: str, *, for_backtest: bool = False) -> set[str]:
    return set(_BACKTEST_EXCLUDED_FAMILIES) if for_backtest else set()


def excluded_family_sql(
    case_study: str, family_column: str = "family", *, for_backtest: bool = False
) -> tuple[str, list[str]]:
    excluded = sorted(excluded_families(case_study, for_backtest=for_backtest))
    if not excluded:
        return "", []

    placeholders = ", ".join("?" for _ in excluded)
    return f" AND {family_column} NOT IN ({placeholders})", excluded


def degenerate_prediction_sql(prediction_hash_column: str = "p.prediction_hash") -> str:
    """生成 SQL 子句，排除任一 fold 中预测为常数的预测集。

    当正则化线性模型在某个 fold 上将全部系数收缩为零时，例如 LASSO 或较高
    ``alpha_frac`` 下的 ElasticNet，该 fold 的预测会成为常数，IC 无定义，
    并在 ``fold_metrics.ic`` 中存为 NULL。此后汇总日频 IC 只会基于其余 fold
    计算，通常产生向上偏差，不能视为有效模型结果。因此，这类预测集不得进入
    回测或后续排行榜。

    返回以 ``" AND "`` 开头、可追加到 WHERE 子句的片段，不需要绑定参数。
    请传入外层查询中表示 ``prediction_hash`` 的列表达式，默认值为
    ``p.prediction_hash``。
    """
    return (
        f" AND {prediction_hash_column} NOT IN "
        "(SELECT prediction_hash FROM fold_metrics WHERE ic IS NULL)"
    )


def filter_active_model_rows(
    df: pl.DataFrame,
    case_study: str,
    *,
    family_col: str = "family",
) -> pl.DataFrame:
    if df.is_empty() or family_col not in df.columns:
        return df

    excluded = excluded_families(case_study)
    if not excluded:
        return df

    return df.filter(~pl.col(family_col).is_in(sorted(excluded)))
