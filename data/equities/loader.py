"""股票数据加载器：市场数据（OHLCV、期权、微观结构）、基本面（SEC 申报文件、XBRL）与持仓数据（13F）。"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH, REPO_ROOT
from utils.data_quality import apply_max_symbols


def _bundled(*parts: str) -> Path:
    """定位随仓库一同提供的数据集。

    ML4T_DATA_PATH 默认指向 ``<repo>/data``，因此克隆后无需配置即可找到这些数据。
    如果读者将 ML4T_DATA_PATH 指向其他下载目录，迁移的是自行下载的数据集，
    而非 Git 随仓库提供的数据。因此应回退到仓库副本，而不应对已纳入版本控制的文件报缺失错误。
    """
    external = ML4T_DATA_PATH.joinpath(*parts)
    return external if external.exists() else REPO_ROOT.joinpath("data", *parts)


# --------------------------------------------------------------------------------
# AlgoSeek 数据集
# --------------------------------------------------------------------------------
#
# 本书使用四个 AlgoSeek 数据集。其中三个在下方页面公开发布，无需账号或 API 密钥；
# 第四个是 S&P 500 日频 K 线，经 AlgoSeek 授权随本仓库提供
# （见 data/README.md#attribution）。
#
# 三份下载数据中有两份是 CSV，而这里的加载函数都读取 parquet，因此处理顺序是：
# 下载 -> algoseek_convert.py -> 期权数据另需一个构建脚本 -> 加载函数。
# 逐笔成交与报价已经是 parquet，目录布局也符合加载函数的扫描规则，只需解压。
# 下面的说明会在数据集缺失时显示给读者，因此应指出这一处理流程，而非提供一个供读者发信询问的地址。

ALGOSEEK_PAGE = "https://algoseek.com/ml-for-trading/"
ALGOSEEK_CONVERT = "data/equities/market/algoseek_convert.py"

_NASDAQ100_MINUTE_BARS_INSTRUCTIONS = f"""AlgoSeek publishes this dataset for the book.
No account, no API key, no license request.

  1. Download nasdaq-100-constituents-taq-ext.zip (5.9 GB) from
     {ALGOSEEK_PAGE}
  2. Convert it to the layout this loader reads:
     uv run python {ALGOSEEK_CONVERT} \\
       --dataset nasdaq100-minute-bars --source <path to the zip>

Coverage: 505 trading days, 2020-01-02 to 2021-12-31, extended-hours minute bars."""

_SP500_OPTIONS_INSTRUCTIONS = f"""AlgoSeek publishes this dataset for the book.
No account, no API key, no license request.

  1. Download options_daily_greeks_sp500.zip (14.1 GB) from
     {ALGOSEEK_PAGE}
  2. Convert it to the layout this loader reads:
     uv run python {ALGOSEEK_CONVERT} \\
       --dataset sp500-options --source <path to the zip>

The archive holds 1,275,314 gzipped files, so unpacking it first and pointing
--source at the extracted directory is considerably faster than reading from
the zip.

Coverage: 1,259 trading days 2017-2021, 634 symbols, full daily chains with Greeks."""


def _nasdaq100_taq_instructions(base_path: Path) -> str:
    """逐笔数据的获取说明；发布格式为 parquet，无需转换。"""
    return f"""AlgoSeek publishes this dataset for the book.
No account, no API key, no license request.

  1. Download symbol=AAPL.zip (67 MB) from
     {ALGOSEEK_PAGE}
  2. Unzip it into the partition this loader scans — the archive holds the two
     date=YYYYMMDD.parquet files, not the symbol directory, so name it yourself:
     unzip -q "symbol=AAPL.zip" "*.parquet" -d "{base_path / "symbol=AAPL"}"

Naming the members matters: Dropbox writes a stray root entry into the archive,
and unzipping without "*.parquet" warns and exits 2 having extracted them anyway.

Already parquet in the layout this loader reads, so there is nothing to convert.

Coverage: AAPL on 2020-03-13 and 2020-03-16, trades and NBBO quote events."""


def _derived_from_raw_options(build_script: str) -> str:
    """由原始期权链构建的数据集的获取说明。"""
    return f"""This dataset is derived from the raw S&P 500 option chains.

  1. Obtain the raw chains first — download options_daily_greeks_sp500.zip
     (14.1 GB) from {ALGOSEEK_PAGE} and convert it:
     uv run python {ALGOSEEK_CONVERT} --dataset sp500-options --source <path>
  2. Build this dataset from them:
     uv run python {build_script}"""


def load_sp500_index() -> pl.DataFrame:
    """加载仓库内置的 S&P 500 指数 OHLCV 数据。

    该数据随 ML4T 仓库提供，无需另行下载或配置 API 密钥，覆盖 1980 年以来的
    S&P 500 指数日频行情。

    返回：
        包含 timestamp、open、high、low、close 字段的 DataFrame。

    示例：
        >>> sp500 = load_sp500_index()
        >>> sp500.head()
    """
    path = _bundled("equities", "market", "sp500", "sp500.csv")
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
    lazy: bool = False,
) -> pl.DataFrame | pl.LazyFrame:
    """加载美国股票数据集（NASDAQ Data Link，1962-2018）。

    数据集包含 3,199 家美国公司，包括已退市股票，不存在生存者偏差。

    参数：
        symbols: 可选的标的筛选列表，例如 ["AAPL", "MSFT"]。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        max_symbols: 最多保留观测最多的 N 个标的；0 表示全部。
        lazy: 返回尚未执行的查询计划，而非已收集的数据框，使调用方自己的 ``select``
            和 ``filter`` 下推到 parquet 扫描，而不是应用于已经物化的数据框。
            面板有 14 列、1,450 万行：2026-09-10 实测，读取其中六列时，
            立即执行会收集一个 1.40 GB 数据框，峰值 RSS 为 2.88 GB；
            延迟 collect 则收集一个 0.53 GB 数据框，峰值 RSS 为 1.66 GB。

    返回：
        包含 timestamp、symbol、open、high、low、close、volume、adj_close 等列的 DataFrame；
        ``lazy=True`` 时返回生成该数据框的 LazyFrame。
    """
    path = ML4T_DATA_PATH / "equities" / "market" / "us_equities" / "us_equities.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="US Equities Dataset",
            path=path,
            download_script="data/equities/market/us_equities/download.py",
            requires_api_key="QUANDL_API_KEY",
        )

    # 使用延迟扫描将筛选条件下推到 parquet，以便裁剪行组。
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

    lf = apply_max_symbols(lf, max_symbols)
    return lf if lazy else lf.collect()


# group_by_dynamic 的重采样聚合规则
# 重采样后的 vwap 是组成数据的成交量加权均值，不能按位置任选一个值。
# 这里其他条目取首值、末值、极值或总和，对各自的列都适用；这恰好容易使此处出错：
# 列表形式会诱使人再用第五种按位置取值的方法，而 `.mean()` 看起来像是正确选择。
# 只有窗口内成交量均匀时，`.mean()` 才正确。日内成交量在交易时段中呈 U 形，
# 因而开盘和收盘时误差最大，而微观结构案例恰恰最关注这些时点。
#
# 没有成交的分钟不作贡献，也不会拉低权重：恰在 `volume` 为 0 时，`vwap` 为空。
# 空权重从两个求和项中同时排除，不会被视作价格为零的一股。
# 整个窗口都无成交时，不存在成交量加权价格，因此结果为空，而非发生除零。
_VWAP_WEIGHT = pl.when(pl.col("vwap").is_not_null()).then(pl.col("volume")).otherwise(None)
_TRADE_OHLCV_AGGS = [
    pl.col("open").first().alias("open"),
    pl.col("high").max().alias("high"),
    pl.col("low").min().alias("low"),
    pl.col("close").last().alias("close"),
    pl.col("volume").sum().alias("volume"),
    pl.when(_VWAP_WEIGHT.sum() > 0)
    .then((pl.col("vwap") * _VWAP_WEIGHT).sum() / _VWAP_WEIGHT.sum())
    .otherwise(None)
    .alias("vwap"),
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

# NYSE 与 NASDAQ 使用相同的美国股票交易日历，每个交易日及其开收盘时间都相同，
# 因此选用任一交易所名称都会得到相同边界。
# nasdaq100_microstructure 的 `config/setup.yaml` 声明使用 NYSE。
_SESSION_CALENDAR = "NYSE"


@lru_cache(maxsize=1)
def _exchange_sessions() -> pl.DataFrame:
    """每个交易时段一行，记录日期以及交易所的开收盘时间。

    AlgoSeek 档案中的时间戳是未附时区信息的美国东部时间，
    因此边界也转换为东部时间并去掉时区信息，以便直接比较。
    """
    import pandas_market_calendars as mcal

    schedule = mcal.get_calendar(_SESSION_CALENDAR).schedule(
        start_date="1990-01-01", end_date="2035-12-31"
    )
    eastern = {
        name: schedule[name].dt.tz_convert("America/New_York").dt.tz_localize(None).to_numpy()
        for name in ("market_open", "market_close")
    }
    return pl.DataFrame(
        {
            "session_date": pl.Series(schedule.index.to_numpy()).cast(pl.Date),
            "session_open": pl.Series(eastern["market_open"], dtype=pl.Datetime("us")),
            "session_close": pl.Series(eastern["market_close"], dtype=pl.Datetime("us")),
        }
    )


def _filter_to_exchange_sessions(lf: pl.LazyFrame) -> pl.LazyFrame:
    """逐交易时段保留交易所开市期间的 K 线。

    固定的 09:30-16:00 时间边界在每年两个提前收市的交易日会出错：
    NYSE 与 NASDAQ 在感恩节次日和平安夜于美国东部时间 13:00 收市，
    固定边界却会把这些日期 13:00-16:00 的成交记录当成普通 K 线保留。
    这些截面很稀疏：nasdaq100_microstructure 开发窗口中最窄的五个 15 分钟截面，
    都是 2020-11-27 和 2020-12-24 的收市后 K 线，只有 40 至 52 个标的，而中位数为 102。
    这对分布影响不大，却会影响全标的池排名，以及需要两条腿都成交的多空组合。

    交易所没有开市的日期也出于同样原因被剔除。
    """
    columns = lf.collect_schema().names()
    return (
        lf.with_columns(pl.col("timestamp").dt.date().alias("_session_date"))
        .join(
            _exchange_sessions().lazy(),
            left_on="_session_date",
            right_on="session_date",
            how="inner",
        )
        .filter(
            (pl.col("timestamp") >= pl.col("session_open"))
            & (pl.col("timestamp") < pl.col("session_close"))
        )
        .select(columns)
    )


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
    """加载 AlgoSeek NASDAQ-100 K 线数据。

    默认返回分钟级成交 OHLCV，并按交易所自身的交易时段筛选。
    支持重采样到更低频率、可选的买卖报价 OHLCV，以及包含 60 个原始列的微观结构模式。

    参数：
        frequency: K 线频率。``"1m"`` 返回原始分钟 K 线，不重采样；
            ``"5m"``/``"15m"``/``"30m"``/``"1h"``/``"4h"`` 通过
            ``group_by_dynamic`` 重采样。``include_microstructure=True`` 时忽略。
        symbols: 可选的标的筛选列表。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        include_quotes: 为 True 时，在成交 OHLCV 之外包含买卖报价 OHLCV 列。
            风险层按买卖报价执行时需要这些列。``include_microstructure=True`` 时忽略。
        include_microstructure: 为 True 时返回全部 60 个原始 AlgoSeek 列，
            不进行列投影、常规交易时段筛选或重采样。
            与 ``frequency != "1m"`` 和 ``include_quotes`` 互斥。
        regular_hours: 为 True（默认）时，只保留交易所开市期间的 K 线。
            边界取 NYSE 日历给出的开收盘时间，而非固定的 09:30-16:00。
            因此每年两个在美国东部时间 13:00 收市的交易日会截到 13:00，
            未开市日期会被剔除。``include_microstructure=True`` 时忽略。
        lazy: 为 True 时返回 LazyFrame，以延迟执行。
        max_symbols: 最多保留 N 个随机标的；0 表示全部。抽样结果由种子确定。

    返回：
        包含以下列的 DataFrame；``lazy=True`` 时返回 LazyFrame：

        - 默认：``[timestamp, symbol, open, high, low, close, volume]``。
        - 启用 ``include_quotes``：增加 ``bid_open, bid_high, bid_low,
          bid_close, ask_open, ask_high, ask_low, ask_close``。
        - 启用 ``include_microstructure``：全部 60 个原始 AlgoSeek 列。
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
            instructions=_NASDAQ100_MINUTE_BARS_INSTRUCTIONS,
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
        # 将 AlgoSeek 的 `VolumeWeightPrice` 列纳入投影，因为按 VWAP 成交的回测需要成交所在 K 线的该值。
        # 恰在 `volume` 为 0、即该分钟没有成交时，此值为空。下面的 OHLC 筛选不会删除这些行，
        # 因为成交价格沿用最近一次成交记录，并不为空。因此，空 vwap 按设计会传给调用方：
        # 没有成交的分钟就没有成交量加权价格；若不返回空值，就只能用沿用的过时收盘价冒充。
        pl.col("vwap"),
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
        lf = _filter_to_exchange_sessions(lf)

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
    """加载 AlgoSeek 的 S&P 500 成分股日频 OHLCV K 线。

    参数：
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        symbols: 可选标的筛选列表。
        max_symbols: 最多保留 N 个随机标的；0 表示全部。抽样结果由种子确定。

    返回：
        包含 timestamp、symbol、open、high、low、close、volume、adj_factor
        的 DataFrame；adj_factor 是用于拆股调整的累计价格因子。

    覆盖范围：635,703 行、638 个标的，2017-01-03 至 2021-12-31。

    数据随仓库提供，位于 data/equities/market/sp500/daily_bars.parquet，
    经 AlgoSeek 授权再分发；见 data/README.md#attribution。
    """
    path = _bundled("equities", "market", "sp500", "daily_bars.parquet")
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="S&P 500 Daily Bars",
            path=path,
            instructions=(
                "This dataset ships with the repository at\n"
                "data/equities/market/sp500/daily_bars.parquet, so a missing file means\n"
                "the checkout is incomplete rather than that a download is outstanding.\n"
                "Restore it with:\n"
                "  git checkout -- data/equities/market/sp500/daily_bars.parquet"
            ),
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

    # 规范数据结构：将 date 重命名为 timestamp，并处理两者同时存在的情况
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
    不要立即收集全量数据。流程中应使用：
      - ``load_sp500_options_surface()``：日频 IV 曲面汇总；
      - ``load_sp500_options_straddles()``：日频 ATM 跨式组合数据。
    本加载器仅供 EDA 与专项深入分析使用。

    函数通过延迟扫描与 Hive 分区裁剪提高读取效率，
    只读取匹配指定日期区间和标的的数据。

    参数：
        symbols: 可选标的列表，例如 ``["AAPL", "MSFT"]``。
        option_type: ``"C"`` 仅看涨期权，``"P"`` 仅看跌期权，``"all"`` 表示两者。
        start_date: 可选起始日期，格式为 YYYY-MM-DD；默认从最早可用日期开始。
        end_date: 可选结束日期，格式为 YYYY-MM-DD；默认到最晚可用日期。
        include_greeks: 为 True 时包含 delta、gamma、theta、vega、rho 字段。
        lazy: 为 True 时返回 LazyFrame 延迟执行；默认 False。
        max_symbols: 最多保留 N 个随机标的；0 表示全部。抽样结果由种子确定。

    返回：
        包含以下字段的 DataFrame；``lazy=True`` 时返回 LazyFrame：
            date, symbol, call_put, option_style, strike, expiration,
            years_to_maturity, days_to_maturity, underlying_price,
            bid, ask, mid_price, implied_vol, theo_price,
            delta, gamma, theta, vega, rho（include_greeks=True 时），
            iv_convergence

    覆盖范围：2017-2021 年，约 500 只 S&P 500 成分股的全部挂牌期权。

    示例：
        >>> # 加载 AAPL 在 2020 年的看涨期权
        >>> calls = load_sp500_options(symbols=["AAPL"], option_type="C",
        ...                            start_date="2020-01-01", end_date="2020-12-31")
        >>> # 大规模查询使用延迟加载
        >>> lf = load_sp500_options(lazy=True)
        >>> filtered = lf.filter(pl.col("implied_vol") > 0.5).collect()
    """
    # 标准路径：按 Hive 方式分区的期权数据
    base_path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options"
    if not base_path.exists() or not list(base_path.glob("year=*")):
        raise DataNotFoundError(
            dataset_name="S&P 500 Options Greeks",
            path=base_path,
            instructions=_SP500_OPTIONS_INSTRUCTIONS,
        )

    # 使用支持 Hive 分区的延迟扫描
    lf = pl.scan_parquet(
        base_path / "**/*.parquet",
        hive_partitioning=True,
    )

    # 统一数据结构：将 date 重命名为 timestamp，并转换为 Date
    if "date" in lf.collect_schema().names():
        lf = lf.with_columns(pl.col("date").cast(pl.Date).alias("timestamp")).drop("date")
    elif lf.collect_schema()["timestamp"] != pl.Date:
        lf = lf.with_columns(pl.col("timestamp").cast(pl.Date))

    # 使用 timestamp 执行日期筛选
    if start_date:
        lf = lf.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
    if end_date:
        lf = lf.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())

    # 应用标的筛选，并下推谓词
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
    日频期权链，并按年份分区，便于分别下载。采用完整 AlgoSeek 数据结构，
    包括 Greeks、隐含波动率与诊断指标。

    参数：
        symbols: 八个可用标的中的可选子集。
        option_type: ``"C"`` 仅看涨期权，``"P"`` 仅看跌期权，``"all"`` 表示两者。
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
            instructions=_derived_from_raw_options(
                "data/equities/market/sp500/build_options_eda.py"
            ),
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
    """加载 sp500_options 跨式组合案例使用的 ATM 区间原始期权链，并保留完整生命周期。

    数据覆盖 2017-2021 年间曾进入 30D ATM 跨式组合候选窗口的每份
    (symbol, strike, expiration) 合约，保留看涨与看跌两条腿从首次挂牌到到期的
    全部日频观测。候选条件为 DTE 属于 [25, 35]、|delta| 属于 [0.35, 0.65]、
    IV 收敛且价差较窄。

    参数：
        symbols: 可选标的筛选列表。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        lazy: 为 True 时返回 LazyFrame 延迟执行。
        max_symbols: 最多保留 N 个随机抽取的标的；0 表示全部。

    返回：
        采用完整 AlgoSeek 期权链数据结构的 DataFrame 或 LazyFrame。
    """
    base_path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_straddles_raw"
    if not base_path.exists() or not list(base_path.glob("year=*.parquet")):
        raise DataNotFoundError(
            dataset_name="S&P 500 Options — ATM-band straddle raw chains",
            path=base_path,
            instructions=_derived_from_raw_options(
                "data/equities/market/sp500/build_options_straddles_raw.py"
            ),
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
    """加载 S&P 500 期权日频 IV 曲面汇总。

    每个 (symbol, date) 对应一行，包含 7d/30d/90d 期限的 ATM 隐含
    波动率、25-delta 风险逆转、期限结构斜率与比率、买卖价差
    及 IV 收敛质量。

    字段：timestamp、symbol、iv_30_atm、iv_7_atm、iv_90_atm、
    iv_30_put_25d, iv_30_call_25d, skew_rr_30_25d, spread_atm_30,
    qc_converged_share, term_slope_near_atm, term_slope_far_atm,
    term_ratio_atm, term_convexity, skew_to_atm_ratio.

    隐含波动率由求解得到，并非直接报价；供应商将求解失败记录为 -1，而非缺失值。
    这些占位值及由它们派生的所有曲面指标都会以空值返回，
    使调用方将无法获得的数值识别为缺失，而非负波动率。见 ``_null_unsolved_iv``。

    sp500_equity_option_analytics/03_financial_features.py 使用此数据，
    也展示了如何从原始期权链计算这份汇总。
    """
    path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_surface_daily.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="S&P 500 Options — Daily IV Surface",
            path=path,
            instructions=_derived_from_raw_options(
                "data/equities/market/sp500/materialize_options.py"
            ),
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
    return _null_unsolved_iv(df).sort(["timestamp", "symbol"])


#: 曲面指标及各自计算所用的隐含波动率，依据
#: ``data/equities/market/sp500/materialize_options.py``。
#: 指标是否有效取决于输入是否成功求解，因此将占位值置空时，
#: 也必须将根据它计算的差值和比值置空。
_IV_LEVELS = (
    "iv_30_atm",
    "iv_7_atm",
    "iv_90_atm",
    "iv_30_put_25d",
    "iv_30_call_25d",
)
_IV_DERIVED = {
    "skew_rr_30_25d": ("iv_30_put_25d", "iv_30_call_25d"),
    "term_slope_near_atm": ("iv_30_atm", "iv_7_atm"),
    "term_slope_far_atm": ("iv_90_atm", "iv_30_atm"),
    "term_ratio_atm": ("iv_90_atm", "iv_7_atm"),
    "term_convexity": ("iv_7_atm", "iv_90_atm", "iv_30_atm"),
    "skew_to_atm_ratio": ("iv_30_put_25d", "iv_30_call_25d", "iv_30_atm"),
}


def _null_unsolved_iv(df: pl.DataFrame) -> pl.DataFrame:
    """隐含波动率求解失败时返回空值，而非 -1。

    期权链中每份合约都有一个报价，隐含波动率由该报价数值反解。
    求解不收敛时，供应商写入 -1，而 ``materialize_options.py`` 会继续传递该占位值：
    将未求解的一条腿与已求解的一条腿取平均，会留下一个不再明显是占位值的负数，
    跨期限或行权价计算的所有差值与比值也会继承这一问题。

    负的年化标准差无法供调用方使用，而且比缺失值更糟：
    它不会被 ``drop_nulls`` 删除，会排在排序底部，还会进入均值计算。
    在此统一处理，使所有数据使用者对文件如何处理求解失败获得相同答案，
    无需各自重新发现这一问题。
    """
    levels = [c for c in _IV_LEVELS if c in df.columns]
    if not levels:
        return df
    df = df.with_columns(pl.when(pl.col(c) > 0).then(pl.col(c)).alias(c) for c in levels)
    derived = [
        pl.when(pl.all_horizontal(pl.col(i).is_not_null() for i in inputs if i in levels))
        .then(pl.col(name))
        .alias(name)
        for name, inputs in _IV_DERIVED.items()
        if name in df.columns and any(i in levels for i in inputs)
    ]
    return df.with_columns(derived) if derived else df


def load_sp500_options_straddles(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    """加载 S&P 500 期权日频 30D ATM 跨式组合数据集。

    每个 (symbol, date) 对应一行，包含行权价与到期日匹配的看涨/看跌
    两条腿明细，以及跨式组合层面的 mid、bid/ask、spread、delta、gamma、
    theta、vega、IV、DTE 汇总。``sp500_options/04_financial_features.py``
    使用该数据。
    """
    path = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_straddles_daily.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="S&P 500 Options — Daily 30D ATM Straddles",
            path=path,
            instructions=_derived_from_raw_options(
                "data/equities/market/sp500/materialize_options.py"
            ),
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
    """加载 2020 年 3 月 COVID 暴跌期间的 AlgoSeek TAQ 逐笔数据。

    数据包含微秒精度的逐笔成交与 NBBO 报价事件，覆盖第 3 章对照的两天：
    2020-03-13，以及发生熔断的 2020-03-16。

    参数：
        symbols: 可选的标的筛选列表。公开切片只包含 AAPL；
            完整商业数据采用相同布局，因此磁盘中有其他标的数据的读者也可在此传入。
        event_types: 可选的事件类型筛选列表，可用类型：
            - "TRADE"：已执行成交
            - "TRADE NB"：非约束性成交
            - "TRADE CANCELLED"：成交撤销
            - "QUOTE BID" / "QUOTE ASK"：NBBO 报价
            - "QUOTE BID NB" / "QUOTE ASK NB"：非约束性报价
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。

    返回：
        包含以下列的 DataFrame：
            timestamp（微秒精度）、symbol、event_type、
            price、quantity、exchange、conditions。

    覆盖范围：AAPL 共 21,284,141 个事件，其中 2020-03-13 有 13,651,726 个，
    2020-03-16 有 7,632,415 个。
    """
    base_path = ML4T_DATA_PATH / "equities" / "market" / "microstructure" / "trade_and_quotes"

    algoseek_instructions = _nasdaq100_taq_instructions(base_path)

    if not base_path.exists() or not list(base_path.glob("symbol=*")):
        raise DataNotFoundError(
            dataset_name="Trade and Quotes Tick Data",
            path=base_path,
            instructions=algoseek_instructions,
        )

    # 根据标的筛选条件加载数据
    if symbols:
        # 读取指定标的的分区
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
        # 使用 Hive 分区读取全部数据，仅按 symbol 分区
        data = pl.read_parquet(
            base_path / "**/*.parquet",
            hive_partitioning=True,
        )

    # 应用筛选条件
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

    # 统一数据结构：将 ts_event 重命名为 timestamp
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
    must_exist: bool = True,
) -> pl.DataFrame | Path:
    """加载已解析的 NASDAQ ITCH 消息数据。

    数据来自 NASDAQ TotalView-ITCH 数据流，已预先解析为 ITCH 协议消息，
    并按消息类型存放在不同分区中。

    参数：
        message_types: 可选的消息类型筛选列表，可用类型：
            - "A": Add Order (no attribution)
            - "F": Add Order (with attribution)
            - "E": Order Executed
            - "C": Order Executed with Price
            - "X": Order Cancel
            - "D": Order Delete
            - "U": Order Replace
            - "P": Trade (non-cross)
            - "Q": Cross Trade
            - "I": Imbalance
            - "S": System Event
            - "R": Stock Directory
            - "H": Stock Trading Action
        symbols: 可选的股票代码筛选列表，例如 ["AAPL", "MSFT"]。
        get_base_path: 为 True 时返回解析后的基础路径，而不加载数据。
            适用于需要直接访问消息类型目录的 Notebook。
        must_exist: 消息目录缺失是否应视为错误。对于所有读取方，应设为 True：
            该目录就是数据，缺失时应给出下载说明。第 3 章的解析器 Notebook
            是唯一写入该目录的调用方，它传入 False，以获得应写入的位置。

    返回：
        get_base_path=False（默认）时：包含各消息类型专属列的 DataFrame。
            公共列包括 timestamp、stock、order_reference_number、shares、price。
        get_base_path=True 时：ITCH 消息目录的 Path。

    说明：
        原始 ITCH 文件每个约 5 GB，必须先用第 3 章 Notebook 中的 Rust 或 Python 解析器解析。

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
    if not must_exist and not get_base_path:
        raise ValueError("must_exist=False only makes sense with get_base_path=True")
    # 空目录也视为缺失。解析过程在写入任何内容之前停止时，可能留下空目录；
    # 若调用方只请求路径，就会收到该空目录而非下载说明，随后再因空数据框失败。
    has_messages = base_path.is_dir() and any(
        d.is_dir() and len(d.name) == 1 and d.name.isupper() for d in base_path.iterdir()
    )
    if must_exist and not has_messages:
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

    Chen-Pelger-Zhu（2020）的匿名数据集，包含美国股票的 46 个公司特征
    （会计比率、基于价格的指标）和月度收益。匿名标识在每个已发布数据划分内部保持一致。

    参数：
        split: 要加载的数据划分，可选 "all"、"train"、"valid"、"test"。
            - train: 1967-1986
            - valid: 1987-1991
            - test: 1992-2016
        include_macro: 是否包含宏观变量列。

    返回：
        包含 symbol、timestamp、46 个公司特征和收益的 DataFrame。
    """
    filename = f"firm_characteristics_{split}.parquet"

    path = ML4T_DATA_PATH / "equities" / "firm_characteristics" / filename

    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Firm Characteristics Dataset (Chen-Pelger-Zhu 2020)",
            path=path,
            download_script="data/equities/firm_characteristics/download.py",
        )

    df = pl.read_parquet(path)

    # 将 date 统一为规范数据结构中的 timestamp。
    if "date" in df.columns and "timestamp" not in df.columns:
        df = df.rename({"date": "timestamp"})
    if df["timestamp"].dtype != pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Date))

    required = {"symbol", "timestamp", "split"}
    if missing := required.difference(df.columns):
        raise ValueError(
            f"Outdated firm-characteristics parquet at {path}: missing {sorted(missing)}. "
            "Re-run data/equities/firm_characteristics/download.py --convert to recover "
            "persistent anonymous identifiers from the published tensors."
        )
    if split != "all":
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
        feed: 指定数据流：
            - ``"deep"``：完整订单簿深度，即价位更新；重建 LOB 时必须使用；
            - ``"tops"``：仅最优买卖报价，包括 BBO 报价与成交。
        data_type: 指定数据类型：
            - ``"quotes"``：BBO 报价更新，包括买卖报价及数量；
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


# --- 基本面：SEC 申报文件（10-K、10-Q、8-K）与 XBRL ---


def load_sec_filings(
    form_type: str = "10-K",
    universe: str = "sp100",
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """从合并后的汇总 parquet 加载 SEC 申报文本。

    所有申报表格类型均返回相同的规范数据结构：

        symbol, cik, form, filing_date, period_end, accession_no,
        company_name, year, text, text_length

    参数：
        form_type: SEC 申报表格类型，可选 ``"10-K"``、``"10-Q"``、``"8-K"``。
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
    """逐份生成申报文件的字典记录，供文件系统式迭代使用。

    该生成器替代旧版按股票代码分层的 parquet 目录布局。每条记录均采用规范
    数据结构；过去遍历 ``{form}/{universe}/{TICKER}/{YEAR}.parquet`` 目录树的
    调用方应改为迭代本生成器。

    参数：
        form_type: SEC 申报表格类型，可选 ``"10-K"``、``"10-Q"``、``"8-K"``。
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
    """加载 SEC XBRL 基本面面板（CIK × 季度 × 概念）。

    数据由 `data/equities/fundamentals/xbrl_download.py` 生成，
    来自 SEC XBRL Frames API 的横截面批量快照，并从 Submissions API 连接申报日期，
    以保证历史时点正确性。

    参数：
        concepts: 可选的 us-gaap 概念名称列表，用于保留对应列；
            不区分大小写，例如 ["Assets", "Revenues"]。默认返回全部已获取概念。
        years: 可选的日历年份列表，按 `fiscal_quarter_end` 筛选。
        symbols: 可选的股票代码筛选条件。
        ciks: 可选的 CIK 筛选条件。

    返回：
        包含 symbol、cik、entity_name、fiscal_quarter_end（Date）、
        announcement_date（Date）、accession 的 DataFrame，
        以及每个请求概念对应的一个小写列。

    说明：
        历史时点回测应使用 `announcement_date`，而非会引入前视偏差的 `fiscal_quarter_end`。

        `announcement_date` 是该行最后一项财务事实的申报日期，即该行所有值均已公开的日期。
        每个公司—季度对应一行；Frames API 对一个时期只保留最近申报的数值，
        因此该面板无法展示该时期在重述之前报告的内容。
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
    """加载第 10 章及第 22-23 章 Notebook 使用的 13F 机构持仓数据。

    数据由 `data/equities/positioning/13f_download.py` 生成。
    `put_call` 字段保留 SEC 的证券类型标记，使调用方能将股票多头记录与看跌、看涨期权持仓区分。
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
    date_columns = [
        pl.col(column).str.to_date(strict=False)
        for column in ("report_date", "filing_date")
        if column in data.columns and data[column].dtype == pl.String
    ]
    if date_columns:
        data = data.with_columns(date_columns)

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
    """加载一个季度的 SEC 批量 13F 持仓，覆盖全标的池，约 300 万行。

    数据由 `data/equities/positioning/13f_download.py --mode bulk` 生成。
    采用与 `load_institutional_holdings_13f` 相同的规范数据结构：
    cik、accession_no、issuer、cusip、value_thousands、shares、put_call、
    report_date、filing_date、company_name。
    但它覆盖该窗口内约 5,000-7,000 家申报机构，而非精选机构列表。

    参数：
        quarter: SEC 申报窗口标签，例如 '2024Q3'。SEC 按申报日期标记：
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
