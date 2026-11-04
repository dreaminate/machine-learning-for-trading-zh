"""ETF 标的池数据加载器。"""

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH
from utils.data_quality import apply_max_symbols


def list_etfs() -> list[str]:
    """列出本地数据存储中可用的 ETF 标的。

    返回：
        已排序的 ETF 代码列表，例如 ``["ACWI", "AGG", ..., "XLK"]``。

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
        max_symbols: 最多保留 N 个随机抽取的标的；0 表示全部。抽样结果由种子确定。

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

    # 延迟应用筛选，利用 parquet 谓词下推与行组裁剪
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


def load_etfs_unadjusted(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """加载实际交易收盘价和股数，不针对拆股与分配款项进行复权。

    :func:`load_etfs` 返回复权后的面板，适合计算收益：复权通过除法消除分配款项的影响，
    而比值的两端同除一个因子，比值不会改变。美元金额没有这种抵消关系。
    较早交易日的复权收盘价会远低于基金当时实际交易的价格，例如 SPY 在 2006-01-03 的
    复权价为 87.23 美元，实际交易价为 126.70 美元。因此，基于复权价进行成交额筛选或
    计算每股佣金，会产生累积复权所带来的偏差，回溯越远，偏差越大。

    凡以美元或股数计量的计算，都使用此序列；以收益率计量的计算则使用 :func:`load_etfs`。

    参数：
        symbols: 可选的标的筛选列表，例如 ["SPY", "QQQ"]。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。

    返回：
        包含 timestamp、symbol、close、volume 列的 DataFrame。

    异常：
        DataNotFoundError: 缺少 ``etfs/etf_universe_unadjusted.parquet`` 时抛出。
    """
    path = ML4T_DATA_PATH / "etfs" / "market" / "etf_universe_unadjusted.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="ETF Universe (unadjusted)",
            path=path,
            download_script="data/etfs/market/download.py",
            readme="data/etfs/README.md",
        )

    lf = pl.scan_parquet(path)
    ts_type = lf.collect_schema()["timestamp"]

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

    if ts_type != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    return lf.collect().sort(["symbol", "timestamp"])
