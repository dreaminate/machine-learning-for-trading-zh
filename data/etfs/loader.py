"""ETF 标的池数据加载器。"""

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH
from utils.data_quality import apply_max_symbols


def list_etfs() -> list[str]:
    """列出本地数据存储中可用的 ETF 标的。

    返回：
        已排序的 ETF ticker 列表，例如 ``["ACWI", "AGG", ..., "XLK"]``。

    异常：
        DataNotFoundError: 缺少 ``etfs/etf_universe.parquet`` 时抛出。

    示例：
        >>> list_etfs()[:3]
        ['ACWI', 'ACWX', 'AGG']
    """
    path = ML4T_DATA_PATH / "etfs" / "market" / "etf_universe.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="ETF Universe",
            path=path,
            download_script="data/etfs/market/download.py",
            readme="data/etfs/README.md",
        )
    return pl.scan_parquet(path).select("symbol").unique().collect().to_series().sort().to_list()


def load_etfs(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    """加载动量案例使用的 ETF 标的池。

    参数：
        symbols: 可选标的列表，例如 ``["SPY", "QQQ"]``。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        max_symbols: 最多保留 N 个按固定 seed 随机抽取的标的；0 表示全部。

    返回：
        包含 timestamp、symbol、open、high、low、close、volume 的 DataFrame。
    """
    path = ML4T_DATA_PATH / "etfs" / "market" / "etf_universe.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="ETF Universe",
            path=path,
            download_script="data/etfs/market/download.py",
            readme="data/etfs/README.md",
        )

    lf = pl.scan_parquet(path)
    ts_type = lf.collect_schema()["timestamp"]

    # 以 lazy 方式应用筛选，利用 parquet pushdown 与 row-group pruning
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        lit = (
            pl.lit(start_date).str.to_date()
            if ts_type == pl.Date
            else pl.lit(start_date).str.to_datetime()
        )
        lf = lf.filter(pl.col("timestamp") >= lit)
    if end_date:
        lit = (
            pl.lit(end_date).str.to_date()
            if ts_type == pl.Date
            else pl.lit(end_date).str.to_datetime()
        )
        lf = lf.filter(pl.col("timestamp") <= lit)

    # 筛选后将日频数据统一为 Date，使下推可作用于原始类型
    if ts_type != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    return apply_max_symbols(lf.collect(), max_symbols)
