"""FRED 宏观经济数据加载器。"""

from pathlib import Path

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH


def _load_macro_file(
    path: Path,
    *,
    dataset_name: str,
    download_script: str,
    series: list[str] | None,
    start_date: str | None,
    end_date: str | None,
) -> pl.DataFrame:
    if not path.exists():
        raise DataNotFoundError(
            dataset_name=dataset_name,
            path=path,
            download_script=download_script,
            readme="data/macro/README.md",
            requires_api_key="FRED_API_KEY",
        )

    df = pl.read_parquet(path)
    if "date" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"date": "timestamp"})
    if df["timestamp"].dtype != pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Date))

    if start_date:
        df = df.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
    if end_date:
        df = df.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())
    if series:
        cols = ["timestamp"] + [name for name in series if name in df.columns]
        df = df.select(cols)
    return df


def load_macro(
    series: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """加载 FRED 宏观数据，包括国债收益率和经济指标。

    参数：
        series: 可选的待加载序列列表，使用列名，例如 ["DGS10", "FEDFUNDS"]。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。

    返回：
        包含 date 和各序列列的 DataFrame，采用宽表形式。
    """
    return _load_macro_file(
        ML4T_DATA_PATH / "macro" / "fred_macro.parquet",
        dataset_name="FRED Macro Indicators",
        download_script="data/macro/download.py",
        series=series,
        start_date=start_date,
        end_date=end_date,
    )


def load_macro_initial_release(
    series: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """加载已在本地生成并保存的 ALFRED 首次发布版本市场状态数据。"""
    return _load_macro_file(
        ML4T_DATA_PATH / "macro" / "fred_macro_initial_release.parquet",
        dataset_name="ALFRED Initial-Release Market State",
        download_script="data/macro/download_alfred.py",
        series=series,
        start_date=start_date,
        end_date=end_date,
    )


def load_macro_metadata() -> pl.DataFrame:
    """加载 FRED 宏观序列元数据，包括名称、来源、频率、分组与说明。

    该函数配合 ``load_macro()`` 使用，适合 Notebook 说明主加载函数返回的序列字段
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
