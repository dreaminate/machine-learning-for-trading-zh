"""Convert the AlgoSeek CSV archives to the parquet layout the loaders read.

AlgoSeek publishes three datasets for this book at https://algoseek.com/ml-for-trading/,
as plain Dropbox links with no signup and no account. Two of them are CSV, and every
loader in ``data/equities/loader.py`` reads zstd parquet under a Hive layout, so a
reader who downloads those two cannot run anything until this script has run.

    nasdaq-100-constituents-taq-ext.zip   5.9 GB    NASDAQ-100 extended minute bars
                                                    505 days, 2020-01-02 to 2021-12-31
    options_daily_greeks_sp500.zip       14.1 GB    S&P 500 daily option chains + Greeks
                                                    1,259 days 2017-2021, 634 symbols

The third, ``symbol=AAPL.zip`` (67 MB, NASDAQ-100 trade-and-quote ticks), is already
parquet in the layout ``load_nasdaq100_taq()`` scans. It needs no conversion, only
unzipping into place. Name the members: Dropbox writes a stray root entry into that
archive, and unzipping without ``"*.parquet"`` warns and exits 2:

    unzip -q "symbol=AAPL.zip" "*.parquet" \\
        -d "$ML4T_DATA_PATH/equities/market/microstructure/trade_and_quotes/symbol=AAPL"

The fourth dataset the book uses, the S&P 500 daily bars, ships inside this repository
at ``data/equities/market/sp500/daily_bars.parquet``; nothing to download or convert.

Run from the repository root, once per archive:

    uv run python data/equities/market/algoseek_convert.py \\
        --dataset nasdaq100-minute-bars --source ~/Downloads/nasdaq-100-constituents-taq-ext.zip

    uv run python data/equities/market/algoseek_convert.py \\
        --dataset sp500-options --source ~/Downloads/options_daily_greeks_sp500.zip

``--source`` takes either the ``.zip`` or a directory you have already extracted.
Extracting first is faster for the options archive, which holds **1,275,314** gzip
members: reading them out of the zip pays the archive's index on every open, and
unpacking that many small files is slow on any filesystem and slower on Windows.
Extracting also saves memory - holding that index costs ~0.9 GB for as long as the
archive is open, before a single row is parsed.

Output, under ``$ML4T_DATA_PATH``:

    equities/market/nasdaq100/minute_bars/year=YYYY/month=MM.parquet
    equities/market/sp500/options/year=YYYY/YYYYMMDD.parquet

The options output is the *raw chain*. It is the input to the three build scripts
that produce what the notebooks actually load, and they run after this one:

    uv run python data/equities/market/sp500/build_options_eda.py
    uv run python data/equities/market/sp500/build_options_straddles_raw.py
    uv run python data/equities/market/sp500/materialize_options.py

Both conversions resume: an output partition that already exists is skipped, so an
interrupted run continues where it stopped. The NASDAQ-100 conversion also stages each
day as it is parsed, so a run interrupted midway through a month resumes at the day it
stopped on rather than restarting the month. Pass ``--force`` to rebuild.

The data this holds is small - a parsed day is ~50 MB and an assembly batch a few
hundred - but polars allocates through jemalloc, which by default keeps freed pages
mapped in one arena per worker thread. Measured on the NASDAQ-100 archive, that
retention alone reached 3.3 GB of anonymous memory by the fourth month and stayed
there, against ~100 MB of live data, which is what killed the conversion inside a
memory-capped container (#558). The preamble below makes jemalloc return freed pages
immediately. The full 24-month conversion then completes inside a 2 GB container, peaking
at 1.4 GB and writing the same 48,880,176 rows byte for byte. It has to run before polars
is imported: jemalloc reads its configuration once, when the extension module loads.

The cost is parse throughput: ten days measured 29.4 s at the default and 36.1 s with
this setting, against 2,330 MB and 722 MB of resident memory. ``dirty_decay_ms:1000``
is free but only reaches 1,610 MB, which is not enough to matter for a reader whose
container is the constraint.
"""

from __future__ import annotations

import os

# 放在 `import polars` 之前，原因见上方模块文档字符串。
os.environ.setdefault("_RJEM_MALLOC_CONF", "dirty_decay_ms:0,muzzy_decay_ms:0")

import argparse
import gzip
import io
import re
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from utils.downloading import print_section, resolve_data_dir

# --------------------------------------------------------------------------------
# NASDAQ-100 含延长交易时段的分钟 K 线
# --------------------------------------------------------------------------------

# AlgoSeek 提供 90 列，加载函数读取其中 62 列。删除的列包括：
# 已保留对应成交量列的计数列（TradeAtBidCount）、本书不使用的 FINRA/PRP 拆分列，
# 以及由规范数据结构中的 `symbol` 替代的 SecId。左侧是 CSV 表头，右侧是规范名称。
NASDAQ100_COLUMNS: dict[str, str] = {
    "Date": "date",
    "Ticker": "symbol",
    "TimeBarStart": "time",
    "OpenBarTime": "open_bar_time",
    "OpenBidPrice": "open_bid_price",
    "OpenBidSize": "open_bid_size",
    "OpenAskPrice": "open_ask_price",
    "OpenAskSize": "open_ask_size",
    "FirstTradeTime": "first_trade_time",
    "FirstTradePrice": "first_trade_price",
    "FirstTradeSize": "first_trade_size",
    "HighBidTime": "high_bid_time",
    "HighBidPrice": "high_bid_price",
    "HighBidSize": "high_bid_size",
    "HighAskTime": "high_ask_time",
    "HighAskPrice": "high_ask_price",
    "HighAskSize": "high_ask_size",
    "HighTradeTime": "high_trade_time",
    "HighTradePrice": "high_trade_price",
    "HighTradeSize": "high_trade_size",
    "LowBidTime": "low_bid_time",
    "LowBidPrice": "low_bid_price",
    "LowBidSize": "low_bid_size",
    "LowAskTime": "low_ask_time",
    "LowAskPrice": "low_ask_price",
    "LowAskSize": "low_ask_size",
    "LowTradeTime": "low_trade_time",
    "LowTradePrice": "low_trade_price",
    "LowTradeSize": "low_trade_size",
    "CloseBarTime": "close_bar_time",
    "CloseBidPrice": "close_bid_price",
    "CloseBidSize": "close_bid_size",
    "CloseAskPrice": "close_ask_price",
    "CloseAskSize": "close_ask_size",
    "LastTradeTime": "last_trade_time",
    "LastTradePrice": "last_trade_price",
    "LastTradeSize": "last_trade_size",
    "MinSpread": "min_spread",
    "MaxSpread": "max_spread",
    "CancelSize": "cancel_size",
    "VolumeWeightPrice": "vwap",
    "NBBOQuoteCount": "nbbo_quote_count",
    "TradeAtBid": "trade_at_bid",
    "TradeAtBidMid": "trade_at_bid_mid",
    "TradeAtMid": "trade_at_mid",
    "TradeAtMidAsk": "trade_at_mid_ask",
    "TradeAtAsk": "trade_at_ask",
    "TradeAtCrossOrLocked": "trade_at_cross",
    "Volume": "volume",
    "TotalTrades": "total_trades",
    "FinraVolume": "finra_volume",
    "FinraVolumeWeightPrice": "finra_vwap",
    "UptickVolume": "uptick_volume",
    "DowntickVolume": "downtick_volume",
    "RepeatUptickVolume": "repeat_uptick_volume",
    "RepeatDowntickVolume": "repeat_downtick_volume",
    "UnknownTickVolume": "unknown_tick_volume",
    "TradeToMidVolWeight": "trade_to_mid_vol_weight",
    "TradeToMidVolWeightRelative": "trade_to_mid_vol_weight_rel",
    "TimeWeightBid": "time_weight_bid",
    "TimeWeightAsk": "time_weight_ask",
}

# 字符串列逐字保留 AlgoSeek 的纳秒级日内时间文本，如 "04:00:57.069651992"，
# 任何 datetime 类型都无法无损往返转换。其余列均为数值。
_NASDAQ100_STRING = {"Ticker", "TimeBarStart"} | {
    c for c in NASDAQ100_COLUMNS if c.endswith("Time")
}
_NASDAQ100_INT = {
    "OpenBidSize",
    "OpenAskSize",
    "FirstTradeSize",
    "HighBidSize",
    "HighAskSize",
    "HighTradeSize",
    "LowBidSize",
    "LowAskSize",
    "LowTradeSize",
    "CloseBidSize",
    "CloseAskSize",
    "LastTradeSize",
    "CancelSize",
    "NBBOQuoteCount",
    "TradeAtBid",
    "TradeAtBidMid",
    "TradeAtMid",
    "TradeAtMidAsk",
    "TradeAtAsk",
    "TradeAtCrossOrLocked",
    "Volume",
    "TotalTrades",
    "FinraVolume",
    "UptickVolume",
    "DowntickVolume",
    "RepeatUptickVolume",
    "RepeatDowntickVolume",
    "UnknownTickVolume",
}


def _nasdaq100_schema() -> dict[str, pl.DataType]:
    schema: dict[str, pl.DataType] = {}
    for csv_name in NASDAQ100_COLUMNS:
        if csv_name == "Date":
            schema[csv_name] = pl.Int64
        elif csv_name in _NASDAQ100_STRING:
            schema[csv_name] = pl.String
        elif csv_name in _NASDAQ100_INT:
            schema[csv_name] = pl.Int64
        else:
            schema[csv_name] = pl.Float64
    return schema


def parse_nasdaq100_csv(payload: bytes) -> pl.DataFrame:
    """一个标的在一天内、包含延长交易时段的分钟 K 线，采用规范数据结构。"""
    df = pl.read_csv(
        payload,
        columns=list(NASDAQ100_COLUMNS),
        schema_overrides=_nasdaq100_schema(),
        null_values=[""],
    )
    return (
        df.rename(NASDAQ100_COLUMNS)
        .with_columns(
            pl.col("date").cast(pl.String).str.to_date("%Y%m%d"),
        )
        .with_columns(
            # AlgoSeek 以 K 线开始的分钟标记 K 线，加载函数也据此筛选常规交易时段。
            (pl.col("date").cast(pl.String) + pl.lit(" ") + pl.col("time"))
            .str.to_datetime("%Y-%m-%d %H:%M")
            .alias("timestamp"),
        )
        .select(list(NASDAQ100_COLUMNS.values()) + ["timestamp"])
    )


# --------------------------------------------------------------------------------
# 带 Greeks 的 S&P 500 日频期权链
# --------------------------------------------------------------------------------

# 与 sp500_options 案例读取的期权链数据结构一一对应。
# 删除 AlgoSeek 的三个时间戳列 UnderLastMidTime、LastBidTime、LastAskTime：
# 下游没有代码读取它们，而它们会使最大数据集的宽度增加一倍。
SP500_OPTIONS_COLUMNS: dict[str, str] = {
    "TradeDate": "date",
    "Ticker": "symbol",
    "CallPut": "call_put",
    "OptionStyle": "option_style",
    "Strike": "strike",
    "Expiration": "expiration",
    "YearsToMaturity": "years_to_maturity",
    "DaysToMaturity": "days_to_maturity",
    "UnderLastMidPrice": "underlying_price",
    "LastBidPrice": "bid",
    "LastAskPrice": "ask",
    "LastMidPrice": "mid_price",
    "MidImpliedVol": "implied_vol",
    "MidTheoPrice": "theo_price",
    "MidDelta": "delta",
    "MidGamma": "gamma",
    "MidTheta": "theta",
    "MidVega": "vega",
    "MidRho": "rho",
    "ImpliedVolConvergence": "iv_convergence",
}

_SP500_OPTIONS_SCHEMA: dict[str, pl.DataType] = {
    "TradeDate": pl.Int64,
    "Ticker": pl.String,
    "CallPut": pl.String,
    "OptionStyle": pl.String,
    "Strike": pl.Float64,
    "Expiration": pl.Int64,
    "YearsToMaturity": pl.Float64,
    "DaysToMaturity": pl.Int32,
    "UnderLastMidPrice": pl.Float64,
    "LastBidPrice": pl.Float64,
    "LastAskPrice": pl.Float64,
    "LastMidPrice": pl.Float64,
    "MidImpliedVol": pl.Float64,
    "MidTheoPrice": pl.Float64,
    "MidDelta": pl.Float64,
    "MidGamma": pl.Float64,
    "MidTheta": pl.Float64,
    "MidVega": pl.Float64,
    "MidRho": pl.Float64,
    "ImpliedVolConvergence": pl.String,
}


def parse_sp500_options_csv(payload: bytes) -> pl.DataFrame:
    """一个标的在一天内的期权链，采用规范数据结构。"""
    df = pl.read_csv(
        payload,
        columns=list(SP500_OPTIONS_COLUMNS),
        schema_overrides=_SP500_OPTIONS_SCHEMA,
        null_values=[""],
    )
    return (
        df.rename(SP500_OPTIONS_COLUMNS)
        .with_columns(
            pl.col("date").cast(pl.String).str.to_date("%Y%m%d"),
            pl.col("expiration").cast(pl.String).str.to_date("%Y%m%d"),
        )
        # read_csv 保持文件中的列顺序，其中时间列交错分布，使 mid 位于 ask 之前。
        # 显式选择列，确保布局与交付数据一致。
        .select(list(SP500_OPTIONS_COLUMNS.values()))
    )


# --------------------------------------------------------------------------------
# 从任一档案形式读取一天的数据
# --------------------------------------------------------------------------------

_DAY_ZIP = re.compile(r"(?:^|/)(\d{4})/(\d{8})\.zip$")
_OPTIONS_MEMBER = re.compile(r"(?:^|/)(\d{4})/(\d{8})/([^/]+)\.csv\.gz$")
_NASDAQ_MEMBER = re.compile(r"(?:^|/)(\d{8})/[A-Z0-9]/([^/]+)\.csv$", re.IGNORECASE)


class DaySource:
    """档案中按日组织的成员文件，可来自 zip，也可来自已解压目录。

    ``days()`` 生成 ``(YYYYMMDD, reader)``，调用 ``reader()`` 返回该日的 CSV 内容。
    读取延迟执行，因此恢复运行时，跳过的日期不会产生读取开销。
    """

    def __init__(self, path: Path, dataset: str) -> None:
        self.path = path
        self.dataset = dataset

    def days(self) -> Iterator[tuple[str, object]]:
        if self.path.is_dir():
            yield from self._days_from_directory()
        elif zipfile.is_zipfile(self.path):
            yield from self._days_from_zip()
        else:
            msg = f"--source is neither a directory nor a zip archive: {self.path}"
            raise SystemExit(msg)

    # -- 已解压目录 ------------------------------------------------

    def _days_from_directory(self) -> Iterator[tuple[str, object]]:
        # 解压 NASDAQ-100 档案得到的是按日划分的 zip，而非 CSV，外层 zip 内仍是 zip。
        # 读者只解压一层并指向结果目录并没有做错，因此两种形式都支持读取。
        day_zips = sorted(
            (p for p in self.path.rglob("*.zip") if "__MACOSX" not in p.parts and _day_of(p)),
            key=lambda p: _day_of(p),
        )
        if day_zips:
            for path in day_zips:
                yield _day_of(path), lambda path=path: _read_day_zip(path)
            return

        suffix = "*.csv.gz" if self.dataset == "sp500-options" else "*.csv"
        by_day: dict[str, list[Path]] = defaultdict(list)
        for file in self.path.rglob(suffix):
            # macOS 的 zip 带有保存资源分支的 __MACOSX 镜像目录树。
            if "__MACOSX" in file.parts:
                continue
            day = _day_of(file)
            if day:
                by_day[day].append(file)
        for day in sorted(by_day):
            files = sorted(by_day[day])
            yield day, lambda files=files: [_read_file(f) for f in files]

    # -- zip 压缩包 --------------------------------------------------------

    def _days_from_zip(self) -> Iterator[tuple[str, object]]:
        archive = zipfile.ZipFile(self.path)
        # AlgoSeek 当前提供的期权档案曾在 macOS 上重新打包：所有内容都位于一个顶层文件夹下，
        # 并带有显式目录条目、__MACOSX 镜像目录树和 .DS_Store 文件。
        # 某日文件夹内的目录条目读取后是零字节，read_csv 会拒绝它，
        # 因此按后缀匹配数据成员，不读取该日下的所有名称。
        suffix = ".csv.gz" if self.dataset == "sp500-options" else ".csv"
        names = [
            info.filename
            for info in archive.infolist()
            if not info.is_dir() and "__MACOSX" not in info.filename
        ]

        # NASDAQ-100 每天对应一个内层 zip；期权数据则按日期目录分组。
        inner_zips = [n for n in names if _DAY_ZIP.search(n)]
        if inner_zips:
            for name in sorted(inner_zips, key=lambda n: _DAY_ZIP.search(n).group(2)):
                day = _DAY_ZIP.search(name).group(2)
                yield day, lambda name=name: _read_inner_zip(archive, name)
            return

        by_day: dict[str, list[str]] = defaultdict(list)
        for name in names:
            if not name.endswith(suffix):
                continue
            day = _day_of(Path(name))
            if day:
                by_day[day].append(name)
        for day in sorted(by_day):
            members = sorted(by_day[day])
            yield day, lambda members=members: [_read_member(archive, m) for m in members]


def _day_of(path: Path) -> str | None:
    """根据成员自身名称或其父目录，确定它所属的 YYYYMMDD 日期。"""
    for part in reversed(path.parts):
        stem = part.split(".", 1)[0]
        if len(stem) == 8 and stem.isdigit():
            return stem
    return None


def _read_file(path: Path) -> bytes:
    payload = path.read_bytes()
    return gzip.decompress(payload) if path.suffix == ".gz" else payload


def _read_member(archive: zipfile.ZipFile, name: str) -> bytes:
    payload = archive.read(name)
    return gzip.decompress(payload) if name.endswith(".gz") else payload


def _members_of_day_zip(inner: zipfile.ZipFile) -> list[bytes]:
    return [
        inner.read(m)
        for m in sorted(inner.namelist())
        if _NASDAQ_MEMBER.search(m) and "__MACOSX" not in m
    ]


def _read_inner_zip(archive: zipfile.ZipFile, name: str) -> list[bytes]:
    with zipfile.ZipFile(io.BytesIO(archive.read(name))) as inner:
        return _members_of_day_zip(inner)


def _read_day_zip(path: Path) -> list[bytes]:
    with zipfile.ZipFile(path) as inner:
        return _members_of_day_zip(inner)


# --------------------------------------------------------------------------------
# 转换
# --------------------------------------------------------------------------------


def _log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _parse_day(payloads: list[bytes], parse, workers: int) -> pl.DataFrame | None:
    """解析一天的 CSV。解压与 CSV 解析都会释放 GIL，
    因此使用线程才能让一天 504 个文件的处理耗时可以接受。"""
    frames: list[pl.DataFrame] = []
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            frames = [f for f in pool.map(parse, payloads) if f.height]
    else:
        frames = [f for f in (parse(p) for p in payloads) if f.height]
    if not frames:
        return None
    return pl.concat(frames, how="vertical")


def _write(df: pl.DataFrame, path: Path, compression_level: int = 9) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression="zstd", compression_level=compression_level, statistics=True)
    tmp.replace(path)
    return path.stat().st_size / 1024 / 1024


# 从暂存的每日数据组装一个月时，每批处理的标的数量。各批按标的升序写入，
# 因而最终文件按 (symbol, timestamp) 排列，与整月排序结果完全一致，同时内存中只保留一批。
# 在 200 万行 × 62 列的一个月数据上实测，数据内存占用约 1.0 GB；
# 组装过程在解释器之外的开销为：5 个标的 -> 483 MB、3.7s；
# 10 个 -> 665 MB、3.0s；25 个 -> 1176 MB、2.4s。
_SYMBOL_BATCH = 10


def _assemble_month(staging: Path, out_path: Path) -> tuple[int, int]:
    """将一个月暂存的每日数据合并为加载函数扫描的单个 parquet。

    一次排序整个月会占用约该月数据三倍的内存，因为暂存数据框、拼接结果和排序结果同时存在。
    改为每次读取一批标的后，峰值内存只占整月的一部分；
    将各批次分别追加为行组，可逐行重现整月排序的输出，且顺序完全相同。
    """
    pattern = str(staging / "*.parquet")
    symbols = (
        pl.scan_parquet(pattern)
        .select("symbol")
        .unique()
        .collect()
        .get_column("symbol")
        .sort()
        .to_list()
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    rows = 0
    writer: pq.ParquetWriter | None = None
    try:
        for start in range(0, len(symbols), _SYMBOL_BATCH):
            batch = symbols[start : start + _SYMBOL_BATCH]
            part = (
                pl.scan_parquet(pattern)
                .filter(pl.col("symbol").is_in(batch))
                .sort("symbol", "timestamp")
                .collect()
            )
            rows += part.height
            table = part.to_arrow()
            del part
            if writer is None:
                # 使用适合该数据的 pyarrow 默认字典编码：发布的转换结果为 3.5 GB，
                # 覆盖 505 天，每天 95,480 行 × 62 列，相当于每个 8 字节值约占 1.2 字节。
                # 因此各列重复性很高，字典编码对浮点数和字符串都有收益。
                # 对 K 线形式的数据，它写出的文件比 polars 自身写入器小 10-20%；
                # 对均匀噪声则更大，但这里的数据并非均匀噪声。
                writer = pq.ParquetWriter(
                    tmp,
                    table.schema,
                    compression="zstd",
                    compression_level=9,
                    write_statistics=True,
                )
            writer.write_table(table)
            del table
    finally:
        if writer is not None:
            writer.close()
    tmp.replace(out_path)
    return rows, len(symbols)


def convert_nasdaq100(source: Path, out_root: Path, workers: int, force: bool) -> int:
    """每月一个 parquet，与 load_nasdaq100_bars() 扫描的布局一致。"""
    out_dir = out_root / "equities" / "market" / "nasdaq100" / "minute_bars"
    days = list(DaySource(source, "nasdaq100-minute-bars").days())
    if not days:
        _log(f"No day archives found under {source}")
        return 1

    by_month: dict[tuple[str, str], list[tuple[str, object]]] = defaultdict(list)
    for day, reader in days:
        by_month[(day[:4], day[4:6])].append((day, reader))

    # 放在 minute_bars/ 之外，因为 load_nasdaq100_bars() 以 hive_partitioning=True
    # 扫描 `minute_bars/**/*.parquet`；否则运行被终止后遗留的暂存目录会被当作数据读取，
    # 并带来无法解析的分区键。
    staging_root = out_dir.parent / ".minute_bars_staging"

    _log(f"{len(days)} days across {len(by_month)} months -> {out_dir}")
    total_rows = 0
    for (year, month), entries in sorted(by_month.items()):
        out_path = out_dir / f"year={year}" / f"month={month}.parquet"
        staging = staging_root / f"{year}{month}"
        if out_path.exists() and not force:
            # 该月已发布，因此其暂存每日文件已经用完。在这里清理，而不只在组装后清理，
            # 能处理发布与清理之间运行被终止的情况。否则跳过逻辑会让残留永久存在：
            # 该月不会再次进入处理流程，也就不会再有其他步骤删除这些文件。
            shutil.rmtree(staging, ignore_errors=True)
            _log(f"{year}-{month}: already converted, skipping")
            continue

        t0 = time.time()
        # 每天的数据写出后即释放，不继续保留。一个月约有 21 天，每天约 100 个标的文件；
        # 若一直保留到最后再拼接排序，会同时占用约三份整月数据的内存，
        # 足以让受内存限制的容器在中途终止运行。由于上方按月跳过，终止会丢失所有已解析日期，
        # 重试时又从该月开始，并在同一位置失败。暂存的每日数据则能在中断后保留。
        staging.mkdir(parents=True, exist_ok=True)
        staged = 0
        for n, (day, reader) in enumerate(entries, start=1):
            day_path = staging / f"{day}.parquet"
            if day_path.exists() and not force:
                _log(f"  {day} ({n}/{len(entries)}): already staged")
                staged += 1
                continue
            df = _parse_day(reader(), parse_nasdaq100_csv, workers)
            if df is None:
                _log(f"  {day} ({n}/{len(entries)}): no rows")
                continue
            height = df.height
            # 这里和组装时都进行排序：在这一规模下没有开销，
            # 并让下方逐批筛选利用统计信息跳过整个行组。
            _write(df.sort("symbol", "timestamp"), day_path, compression_level=1)
            del df
            staged += 1
            _log(f"  {day} ({n}/{len(entries)}): {height:,} rows")
        if not staged:
            _log(f"{year}-{month}: nothing to write")
            shutil.rmtree(staging, ignore_errors=True)
            continue

        _log(f"{year}-{month}: assembling {staged} staged days")
        month_rows, n_symbols = _assemble_month(staging, out_path)
        shutil.rmtree(staging, ignore_errors=True)
        total_rows += month_rows
        size_mb = out_path.stat().st_size / 1024 / 1024
        _log(
            f"{year}-{month}: {month_rows:,} rows, {n_symbols} symbols, "
            f"{size_mb:.0f} MB, {time.time() - t0:.0f}s"
        )

    if staging_root.exists() and not any(staging_root.iterdir()):
        staging_root.rmdir()
    _log(f"NASDAQ-100 minute bars: {total_rows:,} rows written")
    return 0


def convert_sp500_options(source: Path, out_root: Path, workers: int, force: bool) -> int:
    """每个交易日一个 parquet，存放在构建脚本匹配的年份目录下。"""
    out_dir = out_root / "equities" / "market" / "sp500" / "options"
    days = list(DaySource(source, "sp500-options").days())
    if not days:
        _log(f"No daily option chains found under {source}")
        return 1

    _log(f"{len(days)} days -> {out_dir}")
    total_rows = 0
    converted = 0
    t_start = time.time()
    for index, (day, reader) in enumerate(days, start=1):
        out_path = out_dir / f"year={day[:4]}" / f"{day}.parquet"
        if out_path.exists() and not force:
            continue

        t0 = time.time()
        df = _parse_day(reader(), parse_sp500_options_csv, workers)
        if df is None:
            _log(f"{day}: no rows")
            continue
        df = df.sort("symbol", "expiration", "call_put", "strike")
        size_mb = _write(df, out_path)
        total_rows += df.height
        converted += 1
        rate = index / max(time.time() - t_start, 1e-9)
        remaining = (len(days) - index) / rate
        _log(
            f"{day} ({index}/{len(days)}): {df.height:,} rows, {df['symbol'].n_unique()} symbols, "
            f"{size_mb:.0f} MB, {time.time() - t0:.0f}s, ~{remaining / 60:.0f} min left"
        )

    _log(f"S&P 500 option chains: {converted} days converted, {total_rows:,} rows written")
    if converted:
        _log("Next, from the repository root:")
        _log("  uv run python data/equities/market/sp500/build_options_eda.py")
        _log("  uv run python data/equities/market/sp500/build_options_straddles_raw.py")
        _log("  uv run python data/equities/market/sp500/materialize_options.py")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert the published AlgoSeek CSV archives to the parquet the loaders read",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["nasdaq100-minute-bars", "sp500-options"],
        help="Which archive to convert",
    )
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="The downloaded .zip, or a directory you have already extracted it to",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH or repo/data)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Threads used to parse one day's files (default: 8)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild partitions that already exist instead of skipping them",
    )
    args = parser.parse_args()

    source = args.source.expanduser()
    if not source.exists():
        _log(f"--source does not exist: {source}")
        return 1

    out_root = resolve_data_dir(args.data_path)
    print_section(f"ALGOSEEK CONVERSION - {args.dataset}")
    _log(f"Source: {source}")
    _log(f"Output: {out_root}")

    if args.dataset == "nasdaq100-minute-bars":
        return convert_nasdaq100(source, out_root, args.workers, args.force)
    return convert_sp500_options(source, out_root, args.workers, args.force)


if __name__ == "__main__":
    sys.exit(main())
