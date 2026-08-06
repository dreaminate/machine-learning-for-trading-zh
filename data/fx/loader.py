"""FX 货币对数据加载器。"""

from typing import Literal

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH
from utils.data_quality import apply_max_symbols


def list_fx_pairs(frequency: Literal["daily", "4h"] = "daily") -> list[str]:
    """列出本地数据存储中可用的货币对。

    参数：
        frequency: 指定检查 ``"daily"`` 或 ``"4h"`` parquet；默认
            ``"daily"``。不同频率的标的池相同。

    返回：
        已排序的 OANDA 货币对代码列表，例如 ``["AUD_JPY", ..., "USD_JPY"]``。

    异常：
        DataNotFoundError: 相关 parquet 缺失时抛出。
        ValueError: ``frequency`` 不在支持范围内时抛出。

    示例：
        >>> list_fx_pairs()[:3]
        ['AUD_JPY', 'AUD_NZD', 'AUD_USD']
    """
    if frequency not in ("daily", "4h"):
        msg = f"frequency must be 'daily' or '4h', got {frequency!r}"
        raise ValueError(msg)
    path = ML4T_DATA_PATH / "fx" / "market" / f"{frequency}.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="FX Pairs",
            path=path,
            download_script="data/fx/market/download.py",
            requires_api_key="OANDA_API_KEY",
        )
    return pl.scan_parquet(path).select("symbol").unique().collect().to_series().sort().to_list()


def load_fx_pairs(
    frequency: Literal["daily", "4h"] = "4h",
    pairs: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    """从 OANDA 加载 FX OHLCV 数据。

    参数：
        frequency: 数据频率，可取 ``"daily"`` 或 ``"4h"``，默认 ``"4h"``。
        pairs: 可选货币对列表，例如 ``["EUR_USD", "GBP_USD"]``。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        max_symbols: 最多保留 N 个按固定 seed 随机抽取的货币对；0 表示全部。

    返回：
        包含 timestamp、symbol、open、high、low、close、volume 的 DataFrame。

    可用货币对（20 个）：
        主要货币对：EUR_USD, GBP_USD, USD_JPY, USD_CHF
        商品货币对：AUD_USD, USD_CAD, NZD_USD
        交叉盘：EUR_GBP, EUR_JPY, EUR_CHF, EUR_CAD, EUR_AUD,
                 GBP_JPY, GBP_CHF, GBP_AUD, AUD_JPY, CHF_JPY,
                 CAD_JPY, NZD_JPY, AUD_NZD

    说明：
        下载时需要 ``OANDA_API_KEY`` 环境变量。
    """
    path = ML4T_DATA_PATH / "fx" / "market" / f"{frequency}.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="FX Pairs",
            path=path,
            download_script="data/fx/market/download.py",
            requires_api_key="OANDA_API_KEY",
        )

    lf = pl.scan_parquet(path)
    ts_type = lf.collect_schema()["timestamp"]
    tz = ts_type.time_zone if isinstance(ts_type, pl.Datetime) else None

    def _ts_literal(date_str: str) -> pl.Expr:
        """构建与字段类型匹配的 literal，并保留已有时区。"""
        if ts_type == pl.Date:
            return pl.lit(date_str).str.to_date()
        lit = pl.lit(date_str).str.to_datetime()
        return lit.dt.replace_time_zone(tz) if tz else lit

    if pairs:
        lf = lf.filter(pl.col("symbol").is_in(pairs))
    if start_date:
        lf = lf.filter(pl.col("timestamp") >= _ts_literal(start_date))
    if end_date:
        if ts_type == pl.Date:
            lf = lf.filter(pl.col("timestamp") <= _ts_literal(end_date))
        else:
            # 日内数据纳入 end_date 当日全部记录，即 timestamp < end_date+1day
            lf = lf.filter(pl.col("timestamp") < _ts_literal(end_date) + pl.duration(days=1))

    # 筛选后将日频数据统一为 Date，使 parquet 可在原始类型上执行下推
    if frequency == "daily" and ts_type != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    return apply_max_symbols(lf.collect(), max_symbols)
