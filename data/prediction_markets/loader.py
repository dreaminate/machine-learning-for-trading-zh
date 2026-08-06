"""预测市场数据加载器：Kalshi 与 Polymarket。"""

from pathlib import Path

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH


def load_kalshi(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """加载 Kalshi 预测市场 OHLCV 数据。

    参数：
        symbols: 可选市场 ticker 列表，例如 ``["KXFED", "KXINFL"]``。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。

    返回：
        包含 timestamp、symbol、open、high、low、close、volume 的 DataFrame。
    """
    path = ML4T_DATA_PATH / "prediction_markets" / "kalshi_events.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Kalshi Prediction Markets",
            path=path,
            download_script="data/prediction_markets/download.py",
            readme="data/prediction_markets/README.md",
        )

    df = pl.read_parquet(path)

    # 统一为标准 schema
    if "timestamp" in df.columns and df["timestamp"].dtype != pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Date))

    if symbols:
        df = df.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        df = df.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
    if end_date:
        df = df.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())

    return df


def load_polymarket(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """加载 Polymarket 预测市场 OHLCV 数据。

    仅包含非政治市场；政治内容已在下载时过滤。

    参数：
        symbols: 可选市场 slug 列表。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。

    返回：
        包含 timestamp、symbol、open、high、low、close、volume 的 DataFrame。
    """
    path = ML4T_DATA_PATH / "prediction_markets" / "polymarket_events.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Polymarket Prediction Markets",
            path=path,
            download_script="data/prediction_markets/download.py",
            readme="data/prediction_markets/README.md",
        )

    df = pl.read_parquet(path)

    # 统一为标准 schema
    if "timestamp" in df.columns and df["timestamp"].dtype != pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Date))

    if symbols:
        df = df.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        df = df.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
    if end_date:
        df = df.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())

    return df
