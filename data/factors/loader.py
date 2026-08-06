"""Fama-French 与 AQR 因子数据加载器。"""

from pathlib import Path
from typing import Literal

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH


def load_ff_factors(
    dataset: Literal["ff3", "ff5", "mom"] = "ff5",
    frequency: Literal["daily", "monthly"] = "monthly",
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """加载 Fama-French 因子收益。

    参数：
        dataset: ``"ff3"``（三因子）、``"ff5"``（五因子）或 ``"mom"``（动量因子）。
        frequency: ``"daily"`` 或 ``"monthly"``。
        start_date: 可选起始日期筛选，格式为 YYYY-MM-DD。
        end_date: 可选结束日期筛选，格式为 YYYY-MM-DD。

    返回：
        包含因子收益及 timestamp/date 字段的 DataFrame。
    """
    filename = f"{dataset}_{frequency}.parquet"
    path = ML4T_DATA_PATH / "factors" / "fama-french" / filename
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Fama-French Factors",
            path=path,
            download_script="data/factors/ff_download.py",
            readme="data/factors/README.md",
        )

    df = pl.read_parquet(path)

    # 统一为标准 schema
    if "date" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"date": "timestamp"})
    if "timestamp" in df.columns and df["timestamp"].dtype != pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Date))

    if "timestamp" in df.columns:
        if start_date:
            df = df.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
        if end_date:
            df = df.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())

    return df


def load_aqr_factors(
    dataset: Literal["qmj", "bab", "hml_devil", "vme"] = "qmj",
) -> pl.DataFrame:
    """加载 AQR 因子收益。

    参数：
        dataset: 因子数据集：
            - ``"qmj"``：Quality Minus Junk；
            - ``"bab"``：Betting Against Beta；
            - ``"hml_devil"``：HML Devil，经质量调整的价值因子；
            - ``"vme"``：Value-Momentum Everywhere。

    返回：
        包含不同地区因子收益的 DataFrame。
    """
    # 文件命名不一致，因此使用显式映射
    file_map = {
        "qmj": "qmj_factors.parquet",
        "bab": "bab_factors.parquet",
        "hml_devil": "hml_devil.parquet",
        "vme": "vme_factors.parquet",
    }
    filename = file_map[dataset]
    path = ML4T_DATA_PATH / "factors" / "aqr" / filename
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="AQR Research Factors",
            path=path,
            download_script="data/factors/aqr_download.py",
            readme="data/factors/README.md",
        )

    return pl.read_parquet(path)
