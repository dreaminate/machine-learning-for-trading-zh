"""权益资产数据加载器：市场数据（OHLCV、期权、微观结构）、基本面（SEC filing、XBRL）与持仓数据（13F）。"""

from pathlib import Path
from typing import Literal

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH
from utils.data_quality import apply_max_symbols


def load_sp500_index() -> pl.DataFrame:
    """加载仓库内置的 S&P 500 指数 OHLCV 数据。

    该数据随 ML4T 仓库提供，无需另行下载或配置 API key，覆盖 1980 年以来的
    S&P 500 指数日频行情。

    返回：
        包含 timestamp、open、high、low、close 字段的 DataFrame。

    示例：
        >>> sp500 = load_sp500_index()
        >>> sp500.head()
    """
    path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "sp500.csv"
    if not path.exists():
        msg = f"S&P 500 index data not found at {path}."
        raise FileNotFoundError(msg)

    df = pl.read_csv(path, try_parse_dates=True)
    if "date" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"date": "timestamp"})
    return df


def load_us_equities(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    """加载 NASDAQ Data Link 的美国股票数据集（1962-2018）。

    数据集包含 3,199 家美国公司及已退市股票，可用于避免生存者偏差。

    参数：
        symbols: 可选标的列表，例如 ``["AAPL", "MSFT"]``。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        max_symbols: 最多保留 N 个按固定 seed 随机抽取的标的；0 表示全部。

    返回：
        包含 timestamp、symbol、open、high、low、close、volume、adj_close
        等字段的 DataFrame。
    """
    path = ML4T_DATA_PATH / "equities" / "market" / "us_equities" / "us_equities.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="US Equities Dataset",
            path=path,
            download_script="data/equities/market/us_equities/download.py",
            requires_api_key="QUANDL_API_KEY",
        )

    # 使用 lazy scan 将筛选条件下推到 parquet，以便执行 row-group pruning。
    lf = pl.scan_parquet(path)
    schema_names = lf.collect_schema().names()

    symbol_col = "ticker" if "ticker" in schema_names else "symbol"
    # 若 date 与 timestamp 同时存在，优先采用标准字段 `timestamp`。旧快照可能同时
    # 包含两者；如在筛选后再重命名，便会与已有 timestamp 冲突。该处理与
    # load_sp500_daily_bars 一致。
    if "timestamp" in schema_names:
        time_col = "timestamp"
        drop_date = "date" in schema_names
    else:
        time_col = "date"
        drop_date = False
    time_type = lf.collect_schema()[time_col]

    if symbols:
        lf = lf.filter(pl.col(symbol_col).is_in(symbols))
    if start_date:
        lit = (
            pl.lit(start_date).str.to_date()
            if time_type == pl.Date
            else pl.lit(start_date).str.to_datetime()
        )
        lf = lf.filter(pl.col(time_col) >= lit)
    if end_date:
        if time_type == pl.Date:
            lf = lf.filter(pl.col(time_col) <= pl.lit(end_date).str.to_date())
        else:
            # Datetime 使用半开区间，确保 end_date 当日非零点记录仍被纳入；
            # 该口径与日内数据加载器一致。
            lf = lf.filter(
                pl.col(time_col) < pl.lit(end_date).str.to_datetime() + pl.duration(days=1)
            )

    if drop_date:
        lf = lf.drop("date")

    renames = {}
    if symbol_col != "symbol":
        renames[symbol_col] = "symbol"
    if time_col != "timestamp":
        renames[time_col] = "timestamp"
    if renames:
        lf = lf.rename(renames)

    if time_type != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    df = lf.collect()
    return apply_max_symbols(df, max_symbols)


# group_by_dynamic 使用的重采样聚合规则
_TRADE_OHLCV_AGGS = [
    pl.col("open").first().alias("open"),
    pl.col("high").max().alias("high"),
    pl.col("low").min().alias("low"),
    pl.col("close").last().alias("close"),
    pl.col("volume").sum().alias("volume"),
]

_QUOTE_OHLCV_AGGS = [
    pl.col("bid_open").first().alias("bid_open"),
    pl.col("bid_high").max().alias("bid_high"),
    pl.col("bid_low").min().alias("bid_low"),
    pl.col("bid_close").last().alias("bid_close"),
    pl.col("ask_open").first().alias("ask_open"),
    pl.col("ask_high").max().alias("ask_high"),
    pl.col("ask_low").min().alias("ask_low"),
    pl.col("ask_close").last().alias("ask_close"),
]

_RESAMPLE_FREQUENCIES = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "4h": "4h"}


def load_nasdaq100_bars(
    frequency: str = "1m",
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    include_quotes: bool = False,
    include_microstructure: bool = False,
    regular_hours: bool = True,
    lazy: bool = False,
    max_symbols: int = 0,
) -> pl.DataFrame | pl.LazyFrame:
    """加载 AlgoSeek NASDAQ-100 bar 数据。

    默认返回美国东部时间 09:30–16:00 的分钟成交 OHLCV。支持重采样到更粗频率、
    可选 bid/ask OHLC，以及包含 61 个供应商原始字段的微观结构模式。加载结果还可能
    包含派生的 ``timestamp`` 和 Hive 分区列。

    参数：
        frequency: Bar 频率。``"1m"`` 返回原始分钟 bar；``"5m"``、``"15m"``、
            ``"30m"``、``"1h"``、``"4h"`` 通过 ``group_by_dynamic`` 重采样。
            ``include_microstructure=True`` 时忽略该参数。
        symbols: 可选标的列表。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        include_quotes: 为 True 时，在成交 OHLCV 之外加入 bid/ask OHLC 字段。
            ``include_microstructure=True`` 时忽略。
        include_microstructure: 为 True 时返回供应商原始微观结构 schema 及 loader
            添加的索引/分区列，不做字段投影、RTH 筛选或重采样。不能与非 ``"1m"``
            频率或 ``include_quotes`` 同时使用。
        regular_hours: 为 True 时筛选 09:30–16:00；微观结构模式下忽略。
        lazy: 为 True 时返回 LazyFrame，延迟执行。
        max_symbols: 最多保留 N 个按固定 seed 选取的标的；0 表示全部。

    返回：
        DataFrame；``lazy=True`` 时返回 LazyFrame：

        - 默认：``[timestamp, symbol, open, high, low, close, volume]``；
        - ``include_quotes=True``：另加 ``bid_open, bid_high, bid_low,
          bid_close, ask_open, ask_high, ask_low, ask_close``；
        - ``include_microstructure=True``：完整供应商字段及可用的索引/分区列。
    """
    if include_microstructure and (frequency != "1m" or include_quotes):
        msg = (
            "include_microstructure=True returns the raw schema and cannot be "
            "combined with resampling (frequency!='1m') or include_quotes."
        )
        raise ValueError(msg)

    hive_path = ML4T_DATA_PATH / "equities" / "market" / "nasdaq100" / "minute_bars"
    if not hive_path.exists() or not list(hive_path.glob("year=*")):
        raise DataNotFoundError(
            dataset_name="NASDAQ-100 Minute Bars",
            path=hive_path,
                instructions="""This dataset requires a commercial license from AlgoSeek.

To obtain the data:
  1. Contact AlgoSeek: https://www.algoseek.com/
  2. Request NASDAQ-100 Minute Bar data (2020-2021)
  3. Download data to: $ML4T_DATA_PATH/algoseek/minute_nq100/
  4. Run extraction: python data/_licensed/algoseek/nasdaq100_minute_bars.py

Note: Academic pricing may be available for educational use.""",
        )

    lf = pl.scan_parquet(hive_path / "**/*.parquet", hive_partitioning=True)

    if start_date:
        lf = lf.filter(pl.col("date") >= pl.lit(start_date).str.to_date())
    if end_date:
        lf = lf.filter(pl.col("date") <= pl.lit(end_date).str.to_date())
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))

    if include_microstructure:
        if max_symbols > 0:
            lf = apply_max_symbols(lf, max_symbols)
        return lf if lazy else lf.collect()

    trade_cols = [
        pl.col("timestamp"),
        pl.col("symbol"),
        pl.col("first_trade_price").alias("open"),
        pl.col("high_trade_price").alias("high"),
        pl.col("low_trade_price").alias("low"),
        pl.col("last_trade_price").alias("close"),
        pl.col("volume"),
    ]
    quote_cols = [
        pl.col("open_bid_price").alias("bid_open"),
        pl.col("high_bid_price").alias("bid_high"),
        pl.col("low_bid_price").alias("bid_low"),
        pl.col("close_bid_price").alias("bid_close"),
        pl.col("open_ask_price").alias("ask_open"),
        pl.col("high_ask_price").alias("ask_high"),
        pl.col("low_ask_price").alias("ask_low"),
        pl.col("close_ask_price").alias("ask_close"),
    ]
    select_cols = trade_cols + quote_cols if include_quotes else trade_cols

    lf = lf.select(select_cols).filter(
        pl.col("open").is_not_null()
        & pl.col("high").is_not_null()
        & pl.col("low").is_not_null()
        & pl.col("close").is_not_null()
    )

    if regular_hours:
        lf = lf.filter(
            (pl.col("timestamp").dt.hour() >= 10)
            | ((pl.col("timestamp").dt.hour() == 9) & (pl.col("timestamp").dt.minute() >= 30))
        ).filter(pl.col("timestamp").dt.hour() < 16)

    lf = lf.sort("symbol", "timestamp")

    if frequency != "1m":
        every = _RESAMPLE_FREQUENCIES.get(frequency)
        if every is None:
            msg = (
                f"Unsupported frequency {frequency!r}. Use: {list(_RESAMPLE_FREQUENCIES)} or '1m'."
            )
            raise ValueError(msg)
        aggs = list(_TRADE_OHLCV_AGGS)
        if include_quotes:
            aggs.extend(_QUOTE_OHLCV_AGGS)
        lf = (
            lf.sort("timestamp")
            .group_by_dynamic("timestamp", every=every, group_by="symbol")
            .agg(aggs)
            .filter(pl.col("open").is_not_null())
            .sort("timestamp", "symbol")
        )

    if max_symbols > 0:
        lf = apply_max_symbols(lf, max_symbols)

    return lf if lazy else lf.collect()


def load_sp500_daily_bars(
    start_date: str | None = None,
    end_date: str | None = None,
    symbols: list[str] | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    """加载 AlgoSeek 的 S&P 500 成分股日频 OHLCV bar。

    参数：
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        symbols: 可选标的筛选列表。
        max_symbols: 最多保留 N 个按固定 seed 随机抽取的标的；0 表示全部。

    返回：
        包含 timestamp、symbol、open、high、low、close、volume、adj_factor
        的 DataFrame；adj_factor 是用于拆股调整的累计价格因子。

    覆盖范围：2017-2021 年，约 638 个标的，包括 S&P 500 成分股及期间调整。
    """
    path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "daily_bars.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="S&P 500 Daily Bars",
            path=path,
            instructions="""This dataset requires a commercial license from AlgoSeek.

To obtain the data:
  1. Contact AlgoSeek: https://www.algoseek.com/
  2. Request S&P 500 Daily OHLCV data (2017-2021)
  3. Download data to: $ML4T_DATA_PATH/algoseek/sp500_daily/
  4. Run extraction: python data/_licensed/algoseek/sp500_daily_bars.py

Note: Academic pricing may be available for educational use.""",
        )

    lf = pl.scan_parquet(path)
    schema_names = lf.collect_schema().names()

    time_col = "date" if "date" in schema_names else "timestamp"
    time_type = lf.collect_schema()[time_col]

    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        lit = (
            pl.lit(start_date).str.to_date()
            if time_type == pl.Date
            else pl.lit(start_date).str.to_datetime()
        )
        lf = lf.filter(pl.col(time_col) >= lit)
    if end_date:
        lit = (
            pl.lit(end_date).str.to_date()
            if time_type == pl.Date
            else pl.lit(end_date).str.to_datetime()
        )
        lf = lf.filter(pl.col(time_col) <= lit)

    # 标准 schema：将 date 重命名为 timestamp，并处理两者同时存在的情况
    if "date" in schema_names and "timestamp" not in schema_names:
        lf = lf.rename({"date": "timestamp"})
    elif "date" in schema_names and "timestamp" in schema_names:
        lf = lf.drop("date")

    # 筛选后将最终保留的 timestamp 字段转换为 Date，并检查其最终类型
    if lf.collect_schema()["timestamp"] != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    data = lf.collect()
    return apply_max_symbols(data, max_symbols)


def load_sp500_options(
    symbols: list[str] | None = None,
    option_type: Literal["C", "P", "all"] = "all",
    start_date: str | None = None,
    end_date: str | None = None,
    include_greeks: bool = True,
    lazy: bool = False,
    max_symbols: int = 0,
) -> pl.DataFrame | pl.LazyFrame:
    """加载 S&P 500 成分股的 AlgoSeek 原始期权 Greeks 数据。

    注意：原始数据约 3.47 亿行，磁盘占用 11 GB，完整载入内存约需 30 GB。
    不要对全量数据执行 eager collect。用于流水线时应优先选择：
      - ``load_sp500_options_surface()``：日频 IV surface 汇总；
      - ``load_sp500_options_straddles()``：日频 ATM straddle 数据。
    本加载器仅供 EDA 与专项深入分析使用。

    函数通过 lazy scan 与 Hive partition pruning 提高读取效率，只读取匹配指定
    日期区间和标的的分区。

    参数：
        symbols: 可选标的列表，例如 ``["AAPL", "MSFT"]``。
        option_type: ``"C"`` 仅 call，``"P"`` 仅 put，``"all"`` 表示两者。
        start_date: 可选起始日期，格式为 YYYY-MM-DD；默认从最早可用日期开始。
        end_date: 可选结束日期，格式为 YYYY-MM-DD；默认到最晚可用日期。
        include_greeks: 为 True 时包含 delta、gamma、theta、vega、rho 字段。
        lazy: 为 True 时返回 LazyFrame 延迟执行；默认 False。
        max_symbols: 最多保留 N 个按固定 seed 随机抽取的标的；0 表示全部。

    返回：
        包含以下字段的 DataFrame；``lazy=True`` 时返回 LazyFrame：
            date, symbol, call_put, option_style, strike, expiration,
            years_to_maturity, days_to_maturity, underlying_price,
            bid, ask, mid_price, implied_vol, theo_price,
            delta, gamma, theta, vega, rho（include_greeks=True 时），
            iv_convergence

    覆盖范围：2017-2021 年，约 500 只 S&P 500 成分股的全部挂牌期权。

    示例：
        >>> # 加载 AAPL 在 2020 年的 call
        >>> calls = load_sp500_options(symbols=["AAPL"], option_type="C",
        ...                            start_date="2020-01-01", end_date="2020-12-31")
        >>> # 大规模查询使用 lazy load
        >>> lf = load_sp500_options(lazy=True)
        >>> filtered = lf.filter(pl.col("implied_vol") > 0.5).collect()
    """
    # 标准路径：按 Hive 方式分区的期权数据
    base_path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options"
    if not base_path.exists() or not list(base_path.glob("year=*")):
        raise DataNotFoundError(
            dataset_name="S&P 500 Options Greeks",
            path=base_path,
            instructions="""This dataset requires a commercial license from AlgoSeek.

To obtain the data:
  1. Contact AlgoSeek: https://www.algoseek.com/
  2. Request S&P 500 Options Greeks data (2017-2021)
  3. Download data to: $ML4T_DATA_PATH/algoseek/options_sp500/
  4. Run extraction: python data/_licensed/algoseek/sp500_options.py

Note: Academic pricing may be available for educational use.""",
        )

    # 使用支持 Hive partitioning 的 lazy scan
    lf = pl.scan_parquet(
        base_path / "**/*.parquet",
        hive_partitioning=True,
    )

    # 统一 schema：将 date 重命名为 timestamp，并转换为 Date
    if "date" in lf.collect_schema().names():
        lf = lf.with_columns(pl.col("date").cast(pl.Date).alias("timestamp")).drop("date")
    elif lf.collect_schema()["timestamp"] != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    # 使用 timestamp 执行日期筛选
    if start_date:
        lf = lf.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
    if end_date:
        lf = lf.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())

    # 应用标的筛选，并下推 predicate
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))

    # 应用期权类型筛选
    if option_type != "all":
        lf = lf.filter(pl.col("call_put") == option_type)

    # 未请求 Greeks 时移除相应字段
    if not include_greeks:
        greek_cols = ["delta", "gamma", "theta", "vega", "rho"]
        existing = [c for c in greek_cols if c in lf.collect_schema().names()]
        if existing:
            lf = lf.drop(existing)

    # 按 timestamp、symbol、expiration、strike 排序
    lf = lf.sort(["timestamp", "symbol", "expiration", "strike"])

    if max_symbols > 0:
        lf = apply_max_symbols(lf, max_symbols)

    return lf if lazy else lf.collect()


_SP500_OPTIONS_S3_BASE = "https://algoseek-public.s3.amazonaws.com/ml4t/sp500_options"


def load_sp500_options_eda(
    symbols: list[str] | None = None,
    option_type: Literal["C", "P", "all"] = "all",
    start_date: str | None = None,
    end_date: str | None = None,
    include_greeks: bool = True,
    max_symbols: int = 0,
) -> pl.DataFrame:
    """加载用于 EDA 的 S&P 500 期权数据集。

    数据包含 AAPL、MSFT、GOOGL、AMZN、JPM、BA、XOM、KO 在 2019-2020 年的
    日频期权链，并按年份分区，便于分别下载。字段采用完整 AlgoSeek schema，
    包括 Greeks、implied volatility 与诊断指标。

    参数：
        symbols: 八个可用标的中的可选子集。
        option_type: ``"C"`` 仅 call，``"P"`` 仅 put，``"all"`` 表示两者。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        include_greeks: 为 False 时移除 delta、gamma、theta、vega、rho。
        max_symbols: 最多保留 N 个随机抽取的标的；0 表示全部。

    返回：
        包含以下字段的 DataFrame：timestamp、symbol、call_put、option_style、
        strike, expiration, years_to_maturity, days_to_maturity,
        underlying_price, bid, ask, mid_price, implied_vol, theo_price,
        delta, gamma, theta, vega, rho, iv_convergence.
    """
    base_path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_eda"
    if not base_path.exists() or not list(base_path.glob("year=*.parquet")):
        raise DataNotFoundError(
            dataset_name="S&P 500 Options — EDA subset",
            path=base_path,
            download_url=f"{_SP500_OPTIONS_S3_BASE}/options_eda/",
        )

    lf = pl.scan_parquet(base_path / "year=*.parquet", hive_partitioning=True)

    if "date" in lf.collect_schema().names():
        lf = lf.with_columns(pl.col("date").cast(pl.Date).alias("timestamp")).drop("date")
    elif lf.collect_schema()["timestamp"] != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    if start_date:
        lf = lf.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
    if end_date:
        lf = lf.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    if option_type != "all":
        lf = lf.filter(pl.col("call_put") == option_type)
    if not include_greeks:
        greek_cols = [
            c
            for c in ("delta", "gamma", "theta", "vega", "rho")
            if c in lf.collect_schema().names()
        ]
        if greek_cols:
            lf = lf.drop(greek_cols)

    df = lf.sort(["timestamp", "symbol", "expiration", "call_put", "strike"]).collect()
    return apply_max_symbols(df, max_symbols)


def load_sp500_options_straddles_raw(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    lazy: bool = False,
    max_symbols: int = 0,
) -> pl.DataFrame | pl.LazyFrame:
    """加载 sp500_options straddle 案例使用的 ATM 区间原始期权链，并保留完整生命周期。

    数据覆盖 2017-2021 年间曾进入 30D ATM straddle 候选窗口的每份
    (symbol, strike, expiration) 合约，保留 call 与 put 两条腿从首次挂牌到到期的
    全部日频观测。候选条件为 DTE 属于 [25, 35]、|delta| 属于 [0.35, 0.65]、
    IV 收敛且价差较窄。

    参数：
        symbols: 可选标的筛选列表。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        lazy: 为 True 时返回 LazyFrame 延迟执行。
        max_symbols: 最多保留 N 个随机抽取的标的；0 表示全部。

    返回：
        采用完整 AlgoSeek 期权链 schema 的 DataFrame 或 LazyFrame。
    """
    base_path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_straddles_raw"
    if not base_path.exists() or not list(base_path.glob("year=*.parquet")):
        raise DataNotFoundError(
            dataset_name="S&P 500 Options — ATM-band straddle raw chains",
            path=base_path,
            download_url=f"{_SP500_OPTIONS_S3_BASE}/options_straddles_raw.tar.zst",
        )

    lf = pl.scan_parquet(base_path / "year=*.parquet", hive_partitioning=True)

    if "date" in lf.collect_schema().names():
        lf = lf.with_columns(pl.col("date").cast(pl.Date).alias("timestamp")).drop("date")
    elif lf.collect_schema()["timestamp"] != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    if start_date:
        lf = lf.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
    if end_date:
        lf = lf.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))

    lf = lf.sort(["timestamp", "symbol", "expiration", "call_put", "strike"])

    if max_symbols > 0:
        lf = apply_max_symbols(lf, max_symbols)

    return lf if lazy else lf.collect()


def load_sp500_options_surface(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    """加载 S&P 500 期权日频 IV surface 汇总。

    每个 (symbol, date) 对应一行，包含 7d/30d/90d tenor 的 ATM implied
    volatility、25-delta risk reversal、期限结构斜率与比率、bid-ask spread
    及 IV 收敛质量。

    字段：timestamp、symbol、iv_30_atm、iv_7_atm、iv_90_atm、
    iv_30_put_25d, iv_30_call_25d, skew_rr_30_25d, spread_atm_30,
    qc_converged_share, term_slope_near_atm, term_slope_far_atm,
    term_ratio_atm, term_convexity, skew_to_atm_ratio.

    ``sp500_equity_option_analytics/03_financial_features.py`` 使用该数据，
    并演示如何从原始期权链计算这组汇总指标。
    """
    path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_surface_daily.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="S&P 500 Options — Daily IV Surface",
            path=path,
            download_url=f"{_SP500_OPTIONS_S3_BASE}/options_surface_daily.parquet",
            derivation_notebook=(
                "case_studies/sp500_equity_option_analytics/03_financial_features.py"
            ),
        )
    df = pl.read_parquet(path)
    if "date" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"date": "timestamp"})
    if start_date:
        df = df.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
    if end_date:
        df = df.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())
    if symbols:
        df = df.filter(pl.col("symbol").is_in(symbols))
    df = apply_max_symbols(df, max_symbols)
    return df.sort(["timestamp", "symbol"])


def load_sp500_options_straddles(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    """加载 S&P 500 期权日频 30D ATM straddle 数据集。

    每个 (symbol, date) 对应一行，包含匹配 strike 与 expiration 的 call/put
    两条腿明细，以及 straddle 层面的 mid、bid/ask、spread、delta、gamma、
    theta、vega、IV、DTE 汇总。``sp500_options/04_financial_features.py``
    使用该数据。
    """
    path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_straddles_daily.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="S&P 500 Options — Daily 30D ATM Straddles",
            path=path,
            download_url=f"{_SP500_OPTIONS_S3_BASE}/options_straddles_daily.parquet",
            derivation_notebook="data/equities/market/sp500/materialize_options.py",
        )
    lf = pl.scan_parquet(path)
    schema_names = lf.collect_schema().names()
    time_col = "date" if "date" in schema_names else "timestamp"
    time_type = lf.collect_schema()[time_col]

    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        lit = (
            pl.lit(start_date).str.to_date()
            if time_type == pl.Date
            else pl.lit(start_date).str.to_datetime()
        )
        lf = lf.filter(pl.col(time_col) >= lit)
    if end_date:
        lit = (
            pl.lit(end_date).str.to_date()
            if time_type == pl.Date
            else pl.lit(end_date).str.to_datetime()
        )
        lf = lf.filter(pl.col(time_col) <= lit)

    if time_col == "date" and "timestamp" not in schema_names:
        lf = lf.rename({"date": "timestamp"})

    df = lf.collect()
    df = apply_max_symbols(df, max_symbols)
    return df.sort(["symbol", "timestamp"])


def load_nasdaq100_taq(
    symbols: list[str] | None = None,
    event_types: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """加载 2020 年 3 月市场暴跌期间的 AlgoSeek TAQ 逐笔数据。

    数据包含成交、各市场中心 BBO 和 NBBO 变更事件。slim 数据集覆盖 AAPL 的
    2020-03-13 与 2020-03-16；完整商业数据可覆盖 2020 年 3 月的更多标的和日期。

    参数：
        symbols: 可选标的列表，例如 ["AAPL"]。完整数据可包含 AAPL、AMZN、MSFT；
            slim 数据只包含 AAPL。
        event_types: 可选事件类型列表：
            - "TRADE"：交易所成交或向市场中心报告的成交；
            - "TRADE NB"：成交价位于 NBBO 或 NBBO 区间内的成交事件；
            - "TRADE CANCELLED"：历史成交的撤销记录；
            - "QUOTE BID" / "QUOTE ASK"：单个市场中心的最优买卖报价；
            - "QUOTE BID NB" / "QUOTE ASK NB"：引发 NBBO 变化的全国最优报价事件。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。

    返回：
        包含 timestamp、symbol、event_type、price、quantity、exchange 和
        conditions 列的 DataFrame。

    数据覆盖范围取决于本地安装的是 slim reader slice 还是完整商业数据集。
    """
    base_path = (
        ML4T_DATA_PATH
        / "equities"
        / "market"
        / "microstructure"
        / "trade_and_quotes"
    )

    algoseek_instructions = """This dataset requires a commercial license from AlgoSeek.

To obtain the data:
  1. Contact AlgoSeek: https://www.algoseek.com/
  2. Request Trade and Quote (TAQ) data for March 2020
  3. Download data to: $ML4T_DATA_PATH/algoseek/taq/
  4. Run extraction: python data/_licensed/algoseek/trade_and_quotes.py

Note: Academic pricing may be available for educational use."""

    if not base_path.exists() or not list(base_path.glob("symbol=*")):
        raise DataNotFoundError(
            dataset_name="Trade and Quotes Tick Data",
            path=base_path,
            instructions=algoseek_instructions,
        )

    # 根据标的筛选条件选择分区。
    if symbols:
        # 只读取指定标的的 Hive 分区。
        dfs = []
        for s in symbols:
            pattern = base_path / f"symbol={s}" / "*.parquet"
            files = list(pattern.parent.glob(pattern.name))
            if files:
                df = pl.read_parquet(files).with_columns(pl.lit(s).alias("symbol"))
                dfs.append(df)
        if not dfs:
            raise DataNotFoundError(
                dataset_name="Trade and Quotes Tick Data",
                path=base_path,
                instructions=algoseek_instructions,
            )
        data = pl.concat(dfs, how="diagonal_relaxed")
    else:
        # 通过 Hive partitioning 读取全部标的分区。
        data = pl.read_parquet(
            base_path / "**/*.parquet",
            hive_partitioning=True,
        )

    # 应用事件类型和日期筛选。
    if event_types:
        data = data.filter(pl.col("event_type").is_in(event_types))
    if start_date:
        data = data.filter(pl.col("timestamp").dt.date() >= pl.lit(start_date).str.to_date())
    if end_date:
        data = data.filter(pl.col("timestamp").dt.date() <= pl.lit(end_date).str.to_date())

    return data.sort(["symbol", "timestamp"])


def load_mbo_data(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    list_files: bool = False,
) -> pl.DataFrame | list[Path]:
    """加载 DataBento MBO（Market-By-Order）逐笔数据。

    数据通过 DataBento API 获取，底层来源为 NASDAQ ITCH 高频订单簿，包含新增、
    撤单、成交、修改及交易等逐订单消息。

    参数：
        symbols: 可选标的列表，例如 ``["NVDA"]``。当前可用数据为 NVDA 在
            2024 年 11 月的 10 个交易日。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        list_files: 为 True 时返回文件路径列表而不加载数据，适合 notebook
            按交易日逐文件迭代。

    返回：
        ``list_files=False``（默认）时，返回包含以下字段的 DataFrame：
            ts_event, symbol, action, side, price, size, order_id, flags
        ``list_files=True`` 时，返回 parquet 文件对应的 Path 列表。

    覆盖范围：2024 年 11 月的 10 个交易日，仅 NVDA。

    示例：
        >>> # 加载全部数据
        >>> df = load_mbo_data(symbols=["NVDA"])
        >>> # 加载指定日期区间
        >>> df = load_mbo_data(symbols=["NVDA"], start_date="2024-11-04", end_date="2024-11-08")
        >>> # 获取文件路径并逐日迭代
        >>> files = load_mbo_data(symbols=["NVDA"], list_files=True)
        >>> for f in files:
        ...     day_df = pl.read_parquet(f)
    """
    base_path = ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "market_by_order"
    if not base_path.exists():
        raise DataNotFoundError(
            dataset_name="DataBento MBO Data",
            path=base_path,
            instructions=(
                "Recommended: manual download from the Databento Download Center.\n"
                "  See data/equities/market/microstructure/MBO_DOWNLOAD.md for step-by-step\n"
                "  instructions (XNAS.ITCH, schema mbo, NVDA, 2024-11-04 to 2024-11-15,\n"
                "  Parquet output, ~$5).\n"
                "\n"
                "Alternative: API script (requires DATABENTO_API_KEY in .env):\n"
                "  uv run python data/equities/market/microstructure/mbo_download.py --estimate-only\n"
                "  uv run python data/equities/market/microstructure/mbo_download.py"
            ),
        )

    # 查找可用标的
    available_symbols = [d.name for d in base_path.iterdir() if d.is_dir()]
    if not available_symbols:
        raise DataNotFoundError(
            dataset_name="DataBento MBO Data",
            path=base_path,
            instructions=(
                "Recommended: manual download from the Databento Download Center.\n"
                "  See data/equities/market/microstructure/MBO_DOWNLOAD.md for step-by-step\n"
                "  instructions (XNAS.ITCH, schema mbo, NVDA, 2024-11-04 to 2024-11-15,\n"
                "  Parquet output, ~$5).\n"
                "\n"
                "Alternative: API script (requires DATABENTO_API_KEY in .env):\n"
                "  uv run python data/equities/market/microstructure/mbo_download.py --estimate-only\n"
                "  uv run python data/equities/market/microstructure/mbo_download.py"
            ),
        )

    # 筛选标的
    load_symbols = symbols if symbols else available_symbols
    load_symbols = [s for s in load_symbols if s in available_symbols]

    if not load_symbols:
        available = ", ".join(available_symbols)
        msg = f"No matching symbols found. Available: {available}"
        raise ValueError(msg)

    # 汇总文件列表
    all_files = []
    for symbol in load_symbols:
        symbol_dir = base_path / symbol
        all_files.extend(sorted(symbol_dir.glob("*.parquet")))

    if not all_files:
        raise DataNotFoundError(
            dataset_name="DataBento MBO Data",
            path=base_path,
            instructions=(
                "Recommended: manual download from the Databento Download Center.\n"
                "  See data/equities/market/microstructure/MBO_DOWNLOAD.md for step-by-step\n"
                "  instructions (XNAS.ITCH, schema mbo, NVDA, 2024-11-04 to 2024-11-15,\n"
                "  Parquet output, ~$5).\n"
                "\n"
                "Alternative: API script (requires DATABENTO_API_KEY in .env):\n"
                "  uv run python data/equities/market/microstructure/mbo_download.py --estimate-only\n"
                "  uv run python data/equities/market/microstructure/mbo_download.py"
            ),
        )

    # 按需直接返回文件列表
    if list_files:
        return sorted(all_files)

    # 加载数据
    dfs = []
    for f in all_files:
        df = pl.read_parquet(f)
        # 根据目录结构推断 symbol
        symbol = f.parent.name
        if "symbol" not in df.columns:
            df = df.with_columns(pl.lit(symbol).alias("symbol"))
        dfs.append(df)

    data = pl.concat(dfs, how="diagonal_relaxed")

    # 统一 schema：将 ts_event 重命名为 timestamp
    if "ts_event" in data.columns and "timestamp" not in data.columns:
        data = data.rename({"ts_event": "timestamp"})

    # 应用日期筛选
    if start_date:
        data = data.filter(pl.col("timestamp").dt.date() >= pl.lit(start_date).str.to_date())
    if end_date:
        data = data.filter(pl.col("timestamp").dt.date() <= pl.lit(end_date).str.to_date())

    return data.sort(["symbol", "timestamp"])


def load_nasdaq_itch(
    message_types: list[str] | None = None,
    symbols: list[str] | None = None,
    get_base_path: bool = False,
) -> pl.DataFrame | Path:
    """加载已经解析的 NASDAQ ITCH 消息数据。

    数据来自 NASDAQ TotalView-ITCH feed，并已预先按 ITCH 协议解析；不同消息类型
    分别存放在独立分区中。

    参数：
        message_types: 可选消息类型列表。可用类型如下：
            - ``"A"``：新增订单，无 attribution；
            - ``"F"``：新增订单，含 attribution；
            - ``"E"``：订单成交；
            - ``"C"``：带成交价的订单成交；
            - ``"X"``：撤单；
            - ``"D"``：删除订单；
            - ``"U"``：替换订单；
            - ``"P"``：普通成交，非 cross；
            - ``"Q"``：cross trade；
            - ``"I"``：imbalance；
            - ``"S"``：系统事件；
            - ``"R"``：证券目录；
            - ``"H"``：证券交易状态。
        symbols: 可选股票代码列表，例如 ``["AAPL", "MSFT"]``。
        get_base_path: 为 True 时返回解析后的基础路径而不加载数据，适合需要直接
            访问消息类型目录的 notebook。

    返回：
        ``get_base_path=False``（默认）时，返回包含对应消息类型字段的 DataFrame；
        常见字段包括 timestamp、stock、order_reference_number、shares、price。
        ``get_base_path=True`` 时，返回 ITCH 消息目录的 Path。

    说明：
        每个原始 ITCH 文件约 5 GB，使用前必须先通过 Rust parser 或第 3 章
        notebook 中的 Python parser 解析。

    示例：
        >>> # 加载全部新增订单
        >>> df = load_nasdaq_itch(message_types=["A", "F"])
        >>> # 获取基础路径以便自定义读取
        >>> itch_path = load_nasdaq_itch(get_base_path=True)
        >>> add_orders = pl.read_parquet(itch_path / "A")
    """
    base_path = (
        ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "nasdaq_itch" / "messages"
    )
    if not base_path.exists():
        raise DataNotFoundError(
            dataset_name="NASDAQ ITCH Parsed Messages",
            path=base_path,
            download_script="data/equities/market/microstructure/nasdaq_itch_download.py",
        )

    # 按需直接返回基础路径
    if get_base_path:
        return base_path

    # 查找可用消息类型，仅接受单个大写字母命名的目录
    available_types = [
        d.name for d in base_path.iterdir() if d.is_dir() and len(d.name) == 1 and d.name.isupper()
    ]
    if not available_types:
        raise DataNotFoundError(
            dataset_name="NASDAQ ITCH Parsed Messages",
            path=base_path,
            download_script="data/equities/market/microstructure/nasdaq_itch_download.py",
        )

    # 筛选消息类型
    load_types = message_types if message_types else available_types
    load_types = [t for t in load_types if t in available_types]

    if not load_types:
        available = ", ".join(sorted(available_types))
        msg = f"No matching message types found. Available: {available}"
        raise ValueError(msg)

    # 加载数据
    dfs = []
    for msg_type in load_types:
        type_dir = base_path / msg_type
        files = sorted(type_dir.glob("*.parquet"))
        if files:
            df = pl.read_parquet(files)
            if "message_type" not in df.columns:
                df = df.with_columns(pl.lit(msg_type).alias("message_type"))
            dfs.append(df)

    if not dfs:
        raise DataNotFoundError(
            dataset_name="NASDAQ ITCH Parsed Messages",
            path=base_path,
            download_script="data/equities/market/microstructure/nasdaq_itch_download.py",
        )

    data = pl.concat(dfs, how="diagonal_relaxed")

    # 按需筛选标的
    if symbols:
        # ITCH 使用 stock 字段表示标的
        stock_col = "stock" if "stock" in data.columns else "symbol"
        if stock_col in data.columns:
            data = data.filter(pl.col(stock_col).is_in(symbols))

    return data


def load_firm_characteristics(
    split: Literal["all", "train", "valid", "test"] = "all",
    include_macro: bool = False,
) -> pl.DataFrame:
    """加载用于机器学习资产定价的公司特征数据集。

    Chen-Pelger-Zhu（2020）匿名化数据集包含约 180 项公司特征，包括会计比率、
    价格类指标及美国股票月度收益，是第 10-16 章采用的标准 benchmark。

    参数：
        split: 指定 ``"all"``、``"train"``、``"valid"`` 或 ``"test"``：
            - train：1967-1989 年，约占 70%；
            - valid：1990-1999 年，约占 15%；
            - test：2000-2016 年，约占 15%。
        include_macro: 是否包含宏观变量字段。

    返回：
        包含约 180 项公司特征及收益率的 DataFrame。
    """
    # 使用标准的 firm_characteristics_*.parquet 命名
    if split == "valid":
        # valid split 从完整数据集派生
        filename = "firm_characteristics_all.parquet"
    else:
        filename = f"firm_characteristics_{split}.parquet"

    path = ML4T_DATA_PATH / "equities" / "firm_characteristics" / filename

    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Firm Characteristics Dataset (Chen-Pelger-Zhu 2020)",
            path=path,
            download_script="data/equities/firm_characteristics/download.py",
        )

    df = pl.read_parquet(path)

    # 统一 schema：将 date 重命名为 timestamp
    if "date" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"date": "timestamp"})
    if df["timestamp"].dtype != pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Date))

    # 按年份添加 split 字段，与 Chen-Pelger-Zhu 方法一致
    if "split" not in df.columns and "timestamp" in df.columns:
        df = df.with_columns(
            pl.when(pl.col("timestamp").dt.year() < 1990)
            .then(pl.lit("train"))
            .when(pl.col("timestamp").dt.year() < 2000)
            .then(pl.lit("valid"))
            .otherwise(pl.lit("test"))
            .alias("split")
        )

    # 若未请求 all，则筛选到指定 split
    if split != "all" and "split" in df.columns:
        df = df.filter(pl.col("split") == split)

    if not include_macro:
        # 按需移除宏观变量字段
        macro_cols = [c for c in df.columns if c.startswith("macro_")]
        if macro_cols:
            df = df.drop(macro_cols)

    return df


def load_iex_hist(
    feed: Literal["tops", "deep"] = "deep",
    data_type: Literal["quotes", "trades", "price_levels", "all"] = "all",
    symbols: list[str] | None = None,
    dates: list[str] | None = None,
    get_raw_files: bool = False,
) -> pl.DataFrame | list[Path]:
    """加载 IEX Exchange 免费公开的 IEX HIST 市场数据。

    IEX 免费提供最近 12 个月滚动历史数据。使用前需先通过 ``iex_hist.py`` 下载，
    再由 ``iex_lob_reconstruction`` notebook 解析。

    参数：
        feed: 指定数据 feed：
            - ``"deep"``：完整订单簿深度，即价位更新；重建 LOB 时必须使用；
            - ``"tops"``：仅 top of book，包括 BBO 报价与成交。
        data_type: 指定数据类型：
            - ``"quotes"``：BBO 报价更新，包括 bid/ask 价格与数量；
            - ``"trades"``：成交记录；
            - ``"price_levels"``：价位更新，仅 DEEP 提供，用于重建 LOB；
            - ``"all"``：全部可用数据类型。
        symbols: 可选标的列表，例如 ``["AAPL", "SPY"]``。
        dates: 可选日期列表，格式为 YYYYMMDD。
        get_raw_files: 为 True 时返回原始 pcap 文件路径列表，而不加载解析后数据；
            适合需要自行解析数据的 notebook。

    返回：
        ``get_raw_files=False``（默认）时，返回所请求数据的 DataFrame；
        ``get_raw_files=True`` 时，返回原始 pcap.gz 文件的 Path 列表。

    说明：
        原始 pcap 文件必须先解析才能使用。``iex_lob_reconstruction`` notebook
        负责解析并将结果保存到标准位置。

    数据许可：
        数据由 IEX 免费提供。访问或使用 IEX Historical Data 即表示同意其使用条款：
        https://www.iexexchange.io/legal/hist-data-terms

    示例：
        >>> # 加载全部 DEEP 数据
        >>> df = load_iex_hist(feed="deep")
        >>> # 仅加载指定标的的成交数据
        >>> trades = load_iex_hist(feed="tops", data_type="trades", symbols=["AAPL"])
        >>> # 获取原始文件以便自定义解析
        >>> raw_files = load_iex_hist(feed="deep", get_raw_files=True)
    """
    feed = feed.lower()
    if feed not in ["tops", "deep"]:
        raise ValueError("feed must be 'tops' or 'deep'")

    base_path = ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "iex" / feed

    if not base_path.exists():
        raise DataNotFoundError(
            dataset_name=f"IEX HIST {feed.upper()} Data",
            path=base_path,
            download_script=f"data/equities/market/microstructure/iex_download.py --{'deep' if feed == 'deep' else 'smallest'}",
        )

    # 按需直接返回原始 pcap 文件
    if get_raw_files:
        raw_files = sorted(base_path.glob("*.pcap.gz"))
        if not raw_files:
            raise DataNotFoundError(
                dataset_name=f"IEX HIST {feed.upper()} Raw Files",
                path=base_path,
                download_script="data/equities/market/microstructure/iex_download.py",
            )
        return raw_files

    # 查找已解析的 parquet 文件
    parsed_path = base_path / "parsed"
    if not parsed_path.exists() or not list(parsed_path.glob("**/*.parquet")):
        # 检查是否存在尚未解析的原始文件
        raw_files = list(base_path.glob("*.pcap.gz"))
        if raw_files:
            raise DataNotFoundError(
                dataset_name=f"IEX HIST {feed.upper()} Parsed Data",
                path=parsed_path,
                download_script="See notebook: 16_iex_lob_reconstruction.py (run to parse raw files)",
            )
        raise DataNotFoundError(
            dataset_name=f"IEX HIST {feed.upper()} Data",
            path=base_path,
            download_script="data/equities/market/microstructure/iex_download.py",
        )

    # 确定需要加载的数据类型
    if data_type == "all":
        if feed == "deep":
            load_types = ["quotes", "trades", "price_levels"]
        else:
            load_types = ["quotes", "trades"]
    else:
        if data_type == "price_levels" and feed == "tops":
            raise ValueError("price_levels only available with DEEP feed")
        load_types = [data_type]

    # 加载数据
    dfs = []
    for dtype in load_types:
        type_path = parsed_path / dtype
        if not type_path.exists():
            continue

        # 查找 parquet 文件，并按需筛选日期
        if dates:
            files = []
            for d in dates:
                files.extend(type_path.glob(f"{d}*.parquet"))
        else:
            files = sorted(type_path.glob("*.parquet"))

        if files:
            df = pl.read_parquet(files)
            if "data_type" not in df.columns:
                df = df.with_columns(pl.lit(dtype).alias("data_type"))
            dfs.append(df)

    if not dfs:
        raise DataNotFoundError(
            dataset_name=f"IEX HIST {feed.upper()} {data_type} Data",
            path=parsed_path,
            download_script="See notebook: 16_iex_lob_reconstruction.py",
        )

    data = pl.concat(dfs, how="diagonal_relaxed")

    # 按需筛选标的
    if symbols and "symbol" in data.columns:
        data = data.filter(pl.col("symbol").is_in(symbols))

    return data.sort("timestamp")


# --- 基本面：SEC filing（10-K、10-Q、8-K）与 XBRL ---


def load_sec_filings(
    form_type: str = "10-K",
    universe: str = "sp100",
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """从合并后的汇总 parquet 加载 SEC filing 文本。

    所有 form 类型均返回相同的标准 schema：

        symbol, cik, form, filing_date, period_end, accession_no,
        company_name, year, text, text_length

    参数：
        form_type: SEC form 类型，可选 ``"10-K"``、``"10-Q"``、``"8-K"``。
        universe: 标的池；``"sp100"`` 对应 10-K/8-K 全文，``"sp500"``
            对应 10-Q MD&A。
        symbols: 可选标的筛选列表。
        start_date: 可选 filing_date 起始日期，格式为 ``YYYY-MM-DD``。
        end_date: 可选 filing_date 结束日期，格式为 ``YYYY-MM-DD``。

    首次使用前下载：
        python data/equities/fundamentals/filings_download.py \\
            --form {form_type} --universe {universe}
    """
    form_slug = form_type.lower().replace("-", "")
    path = (
        ML4T_DATA_PATH
        / "equities"
        / "fundamentals"
        / form_slug
        / universe
        / "reference"
        / f"all_{form_slug}_filings.parquet"
    )

    if not path.exists():
        raise DataNotFoundError(
            dataset_name=f"SEC {form_type} Filings ({universe})",
            path=path,
            download_script=f"data/equities/fundamentals/filings_download.py --form {form_type} --universe {universe}",
            readme="data/equities/fundamentals/README.md",
        )

    data = pl.read_parquet(path)

    if symbols:
        data = data.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        data = data.filter(pl.col("filing_date") >= pl.lit(start_date).str.to_date())
    if end_date:
        data = data.filter(pl.col("filing_date") <= pl.lit(end_date).str.to_date())

    return data


def load_sp500_10q_mda(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """``load_sec_filings("10-Q", "sp500")`` 的便捷封装。

    MD&A 文本保存在标准 ``text`` 字段中；旧版调用方若使用 ``mda_text``，
    应改用 ``text``。

    来源：SEC EDGAR，属公共领域，可再分发。
    覆盖范围：2017-2021 年，约 600 只 S&P 500 成分股，约 9,000 份季报。
    """
    return load_sec_filings(
        form_type="10-Q",
        universe="sp500",
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
    )


def iter_sec_filings(
    form_type: str = "10-K",
    universe: str = "sp100",
    symbols: list[str] | None = None,
):
    """逐份生成 filing 字典记录，供按文件式迭代使用。

    该生成器替代旧版按 ticker 分层的 parquet 目录布局。每条记录均采用标准
    schema；过去遍历 ``{form}/{universe}/{TICKER}/{YEAR}.parquet`` 目录树的
    调用方应改为迭代本生成器。

    参数：
        form_type: SEC form 类型，可选 ``"10-K"``、``"10-Q"``、``"8-K"``。
        universe: 标的池，可选 ``"sp100"`` 或 ``"sp500"``。
        symbols: 可选标的筛选列表。

    生成：
        含以下键的字典：symbol、cik、form、filing_date、period_end、
        accession_no, company_name, year, text, text_length
    """
    df = load_sec_filings(form_type=form_type, universe=universe, symbols=symbols)
    yield from df.iter_rows(named=True)


def load_sec_xbrl_fundamentals(
    concepts: list[str] | None = None,
    years: list[int] | None = None,
    symbols: list[str] | None = None,
    ciks: list[int] | None = None,
) -> pl.DataFrame:
    """加载 SEC XBRL 基本面面板（CIK × quarter × concept）。

    数据由 ``data/equities/fundamentals/xbrl_download.py`` 生成，来源为 SEC
    XBRL Frames API 的横截面批量快照，并连接 Submissions API 的 filing date，
    以满足 point-in-time 正确性要求。

    参数：
        concepts: 可选 us-gaap concept 名称列表，不区分大小写，例如
            ``["Assets", "Revenues"]``；默认返回全部已获取 concept。
        years: 可选日历年份列表，按 ``fiscal_quarter_end`` 筛选。
        symbols: 可选 ticker 筛选列表。
        ciks: 可选 CIK 筛选列表。

    返回：
        包含以下字段的 DataFrame：symbol、cik、entity_name、
        fiscal_quarter_end (Date), announcement_date (Date), accession,
        以及每个已请求 concept 对应的一个小写字段。

    说明：
        point-in-time 回测必须使用 ``announcement_date``，不能使用
        ``fiscal_quarter_end``，否则会引入前视偏差。
    """
    path = ML4T_DATA_PATH / "equities" / "fundamentals" / "xbrl" / "fundamentals.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="SEC XBRL Fundamentals",
            path=path,
            download_script="data/equities/fundamentals/xbrl_download.py",
            readme="data/equities/fundamentals/README.md",
        )

    data = pl.read_parquet(path)

    if symbols:
        data = data.filter(pl.col("symbol").is_in(symbols))
    if ciks:
        data = data.filter(pl.col("cik").is_in(ciks))
    if years:
        data = data.filter(pl.col("fiscal_quarter_end").dt.year().is_in(years))

    if concepts:
        wanted = {c.lower() for c in concepts}
        leading = [
            c
            for c in (
                "symbol",
                "cik",
                "entity_name",
                "fiscal_quarter_end",
                "announcement_date",
                "accession",
            )
            if c in data.columns
        ]
        concept_cols = [c for c in data.columns if c not in leading and c in wanted]
        data = data.select(leading + concept_cols)

    return data


# --- 持仓：13F 机构持仓 ---


def load_institutional_holdings_13f(
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """加载第 10 章及第 22-23 章 notebook 使用的 13F 机构持仓数据。

    数据由 ``data/equities/positioning/13f_download.py`` 生成。
    """
    path = ML4T_DATA_PATH / "equities" / "positioning" / "13f" / "institutional_holdings.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="13F Institutional Holdings",
            path=path,
            download_script="data/equities/positioning/13f_download.py",
            readme="data/equities/positioning/README.md",
        )

    data = pl.read_parquet(path)
    if "filing_date" in data.columns and data["filing_date"].dtype == pl.String:
        data = data.with_columns(pl.col("filing_date").str.to_date(strict=False))

    if start_date and "filing_date" in data.columns:
        data = data.filter(pl.col("filing_date") >= pl.lit(start_date).str.to_date())
    if end_date and "filing_date" in data.columns:
        data = data.filter(pl.col("filing_date") <= pl.lit(end_date).str.to_date())

    return data


def load_13f_stock_features() -> pl.DataFrame:
    """加载由 13F 持仓派生的股票层面特征。"""
    path = ML4T_DATA_PATH / "equities" / "positioning" / "13f" / "stock_features.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="13F Stock Features",
            path=path,
            download_script="data/equities/positioning/13f_download.py",
            readme="data/equities/positioning/README.md",
        )

    return pl.read_parquet(path)


def load_13f_edges() -> pl.DataFrame:
    """加载用于构建图结构的机构到股票边列表。"""
    path = ML4T_DATA_PATH / "equities" / "positioning" / "13f" / "institution_stock_edges.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="13F Institution-Stock Edges",
            path=path,
            download_script="data/equities/positioning/13f_download.py",
            readme="data/equities/positioning/README.md",
        )

    return pl.read_parquet(path)


def load_13f_bulk_holdings(quarter: str) -> pl.DataFrame:
    """加载一个季度的 SEC 全量 13F 持仓，约 300 万行。

    数据由 ``data/equities/positioning/13f_download.py --mode bulk`` 生成，
    schema 与 ``load_institutional_holdings_13f`` 相同，包括 cik、accession_no、
    issuer、cusip、value_thousands、shares、filing_date、company_name；区别在于
    该数据覆盖申报窗口内约 5,000-7,000 家全部申报机构，而非人工筛选的机构列表。

    参数：
        quarter: SEC 申报窗口标签，例如 ``'2024Q3'``。SEC 按 filing date 标记：
            Q1=3-5 月，Q2=6-8 月，Q3=9-11 月，Q4=12 月至次年 2 月。
    """
    path = (
        ML4T_DATA_PATH
        / "equities"
        / "positioning"
        / "13f"
        / "bulk"
        / quarter
        / "institutional_holdings.parquet"
    )
    if not path.exists():
        raise DataNotFoundError(
            dataset_name=f"13F Bulk Holdings ({quarter})",
            path=path,
            download_script=f"data/equities/positioning/13f_download.py --mode bulk --quarters {quarter}",
            readme="data/equities/positioning/README.md",
        )
    return pl.read_parquet(path)
