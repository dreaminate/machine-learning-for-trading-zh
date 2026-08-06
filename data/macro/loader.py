"""FRED 宏观经济数据加载器。"""

from pathlib import Path

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH


def load_macro(
    series: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """加载 FRED 宏观数据，包括美国国债收益率与经济指标。

    参数：
        series: 可选序列字段列表，例如 ``["DGS10", "FEDFUNDS"]``。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。

    返回：
        wide format DataFrame，包含 date 及各序列字段。
    """
    path = ML4T_DATA_PATH / "macro" / "fred_macro.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="FRED Macro Indicators",
            path=path,
            download_script="data/macro/download.py",
            readme="data/macro/README.md",
            requires_api_key="FRED_API_KEY",
        )

    df = pl.read_parquet(path)

    # 统一为标准 schema
    if "date" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"date": "timestamp"})
    if df["timestamp"].dtype != pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Date))

    # 应用筛选条件
    if start_date:
        df = df.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
    if end_date:
        df = df.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())

    # 按需选择指定序列
    if series:
        cols = ["timestamp"] + [s for s in series if s in df.columns]
        df = df.select(cols)

    return df


def load_macro_metadata() -> pl.DataFrame:
    """加载 FRED 宏观序列元数据，包括名称、来源、频率、分组与说明。

    该函数配合 ``load_macro()`` 使用，适合 notebook 说明主 loader 返回的序列字段
    或按类别分组。

    返回：
        包含 series、source_id、native_frequency、group、description、kind、
        formula 的 DataFrame。
    """
    path = ML4T_DATA_PATH / "macro" / "fred_macro_metadata.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="FRED Macro Metadata",
            path=path,
            download_script="data/macro/download.py",
            readme="data/macro/README.md",
            requires_api_key="FRED_API_KEY",
        )

    return pl.read_parquet(path)
