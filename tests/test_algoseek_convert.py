"""AlgoSeek CSV 转 parquet 转换器的契约测试。

AlgoSeek 发布的两套 order-book 数据集都是 CSV；而 ``data/equities/loader.py`` 中的所有 loader 都读取 parquet。
``algoseek_convert.py`` 是用户下载数据后能否顺利运行笔记本的关键环节，因此必须满足 *schema 契约*——loader 从结果中选出的列名、列顺序和 dtype 必须完全正确。
转换器即使运行成功，只要重命名一列，错误也会拖到笔记本内部才出现，而且报错不会指出是哪一列。

该映射通过真实 archive 验证：转换 2020-03 的数据，并与 AlgoSeek 在 4 月交付的数据比较；62 列、所有 dtype 和交付行中的每个值都完全匹配。
这些测试用 fixture 固定该结果，避免后续修改悄然破坏它。
"""

from __future__ import annotations

import gzip
import importlib.util
import io
import sys
import zipfile
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest

import data.download_all as da

CONVERT_PY = Path(da.__file__).parent / "equities" / "market" / "algoseek_convert.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("algoseek_convert", CONVERT_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def convert():
    return _load_module()


# --------------------------------------------------------------------------------
# 按真实 archive 格式构造的 fixture
# --------------------------------------------------------------------------------

# AlgoSeek 发布但 loader 不读取的列。在真实文件中，这些列与保留列交错排列，因此转换器按列名选择。
_DROPPED = [
    "SecId",
    "TotalVolumeWeightPrice",
    "VolumeWeightPriceExcludePRP",
    "TradeAtBidCount",
    "TotalQuoteCount",
    "OddLotTradeCount",
    "RetailTRFBuySize",
]


def _nasdaq100_csv(convert, symbol: str = "AAPL", day: str = "20200313") -> bytes:
    """一个 symbol-day 样本，未保留的列穿插在其中，空字段表示 null。"""
    kept = list(convert.NASDAQ100_COLUMNS)
    header = kept[:5] + _DROPPED[:3] + kept[5:] + _DROPPED[3:]

    def row(minute: str, price: float) -> list[str]:
        values = {name: "" for name in header}
        values.update(
            {
                "Date": day,
                "Ticker": symbol,
                "TimeBarStart": minute,
                "OpenBarTime": f"{minute}:00.000000000",
                "OpenBidPrice": str(price),
                "OpenBidSize": "200",
                "FirstTradePrice": str(price + 0.5),
                "FirstTradeSize": "1785",
                "LastTradePrice": str(price + 1.0),
                "Volume": "7486",
                "TotalTrades": "90",
                "TradeAtBid": "668",
                "TradeAtCrossOrLocked": "0",
                "VolumeWeightPrice": str(price + 0.25),
                "NBBOQuoteCount": "153",
            }
        )
        return [values[name] for name in header]

    lines = [",".join(header), ",".join(row("04:00", 255.1)), ",".join(row("04:01", 259.2))]
    return ("\n".join(lines) + "\n").encode()


def _options_csv(convert, symbol: str = "AAPL", day: str = "20200313") -> bytes:
    """一个 symbol-day 的期权链样本，列顺序与 AlgoSeek 一致。

    真实文件中的时间列穿插在价格列之间，因此转换器不能假定 read_csv 会保留可直接使用的列顺序。
    """
    header = [
        "TradeDate",
        "Ticker",
        "CallPut",
        "OptionStyle",
        "Strike",
        "Expiration",
        "YearsToMaturity",
        "DaysToMaturity",
        "UnderLastMidPrice",
        "UnderLastMidTime",
        "LastBidPrice",
        "LastBidTime",
        "LastMidPrice",
        "LastAskPrice",
        "LastAskTime",
        "MidImpliedVol",
        "MidTheoPrice",
        "MidDelta",
        "MidGamma",
        "MidTheta",
        "MidVega",
        "MidRho",
        "ImpliedVolConvergence",
    ]
    row = [
        day,
        symbol,
        "C",
        "A",
        "250.0",
        "20200417",
        "0.0959",
        "35",
        "255.5",
        "15:59",
        "12.5",
        "15:59:59.592",
        "13.0",
        "13.5",
        "15:59:59.896",
        "0.55",
        "12.9",
        "0.52",
        "0.01",
        "-0.09",
        "0.28",
        "0.11",
        "Converged",
    ]
    return (",".join(header) + "\n" + ",".join(row) + "\n").encode()


# --------------------------------------------------------------------------------
# schema 契约
# --------------------------------------------------------------------------------

# load_nasdaq100_bars() 按此顺序从结果中投影出这些列。若这里发生偏移，读取方的笔记本就会因缺少列而失败。
NASDAQ100_EXPECTED = [
    "date",
    "symbol",
    "time",
    "open_bar_time",
    "open_bid_price",
    "open_bid_size",
    "open_ask_price",
    "open_ask_size",
    "first_trade_time",
    "first_trade_price",
    "first_trade_size",
    "high_bid_time",
    "high_bid_price",
    "high_bid_size",
    "high_ask_time",
    "high_ask_price",
    "high_ask_size",
    "high_trade_time",
    "high_trade_price",
    "high_trade_size",
    "low_bid_time",
    "low_bid_price",
    "low_bid_size",
    "low_ask_time",
    "low_ask_price",
    "low_ask_size",
    "low_trade_time",
    "low_trade_price",
    "low_trade_size",
    "close_bar_time",
    "close_bid_price",
    "close_bid_size",
    "close_ask_price",
    "close_ask_size",
    "last_trade_time",
    "last_trade_price",
    "last_trade_size",
    "min_spread",
    "max_spread",
    "cancel_size",
    "vwap",
    "nbbo_quote_count",
    "trade_at_bid",
    "trade_at_bid_mid",
    "trade_at_mid",
    "trade_at_mid_ask",
    "trade_at_ask",
    "trade_at_cross",
    "volume",
    "total_trades",
    "finra_volume",
    "finra_vwap",
    "uptick_volume",
    "downtick_volume",
    "repeat_uptick_volume",
    "repeat_downtick_volume",
    "unknown_tick_volume",
    "trade_to_mid_vol_weight",
    "trade_to_mid_vol_weight_rel",
    "time_weight_bid",
    "time_weight_ask",
    "timestamp",
]

# option-chain schema，按 sp500_options 案例研究的读取顺序排列。
SP500_OPTIONS_EXPECTED = [
    "date",
    "symbol",
    "call_put",
    "option_style",
    "strike",
    "expiration",
    "years_to_maturity",
    "days_to_maturity",
    "underlying_price",
    "bid",
    "ask",
    "mid_price",
    "implied_vol",
    "theo_price",
    "delta",
    "gamma",
    "theta",
    "vega",
    "rho",
    "iv_convergence",
]


def test_nasdaq100_schema_matches_what_the_loader_projects(convert):
    df = convert.parse_nasdaq100_csv(_nasdaq100_csv(convert))
    assert df.columns == NASDAQ100_EXPECTED


def test_nasdaq100_dtypes(convert):
    df = convert.parse_nasdaq100_csv(_nasdaq100_csv(convert))
    schema = df.schema
    assert schema["date"] == pl.Date
    assert schema["timestamp"] == pl.Datetime("us")
    assert schema["symbol"] == pl.String
    # 纳秒级时间文本无法通过 datetime 类型往返保留。
    assert schema["open_bar_time"] == pl.String
    assert schema["first_trade_price"] == pl.Float64
    assert schema["volume"] == pl.Int64


def test_nasdaq100_timestamp_is_the_bar_open(convert):
    """loader 会据此过滤常规交易时段，因此 timestamp 必须使用标签所对应的分钟。"""
    df = convert.parse_nasdaq100_csv(_nasdaq100_csv(convert))
    assert df["timestamp"].to_list() == [
        datetime(2020, 3, 13, 4, 0),
        datetime(2020, 3, 13, 4, 1),
    ]
    assert df["date"].to_list() == [date(2020, 3, 13)] * 2


def test_nasdaq100_blank_fields_become_null(convert):
    """AlgoSeek 会将字段留空，而不是写入 0；这一区别很重要：没有撤单时，cancel_size 应为 null，而不是 0。"""
    df = convert.parse_nasdaq100_csv(_nasdaq100_csv(convert))
    assert df["cancel_size"].to_list() == [None, None]
    assert df["finra_vwap"].to_list() == [None, None]


def test_nasdaq100_maps_the_columns_that_are_easy_to_confuse(convert):
    """TradeAtBid 和 TradeAtBidCount、Volume 和 TotalVolume、VolumeWeightPrice 和
    TotalVolumeWeightPrice：每对名称只差一个后缀，但数值相差一个数量级；选错列时不会报错。"""
    df = convert.parse_nasdaq100_csv(_nasdaq100_csv(convert))
    row = df.row(0, named=True)
    assert row["trade_at_bid"] == 668
    assert row["volume"] == 7486
    assert row["total_trades"] == 90
    assert row["vwap"] == pytest.approx(255.35)
    assert row["trade_at_cross"] == 0


def test_sp500_options_schema_and_order(convert):
    """read_csv 会保留文件中的顺序，因此 mid 会排在 ask 之前。AlgoSeek 交付的数据顺序是 bid、ask、mid_price；案例研究有些位置会按位置读取。"""
    df = convert.parse_sp500_options_csv(_options_csv(convert))
    assert df.columns == SP500_OPTIONS_EXPECTED
    row = df.row(0, named=True)
    assert (row["bid"], row["ask"], row["mid_price"]) == (12.5, 13.5, 13.0)


def test_sp500_options_dates_are_parsed(convert):
    df = convert.parse_sp500_options_csv(_options_csv(convert))
    row = df.row(0, named=True)
    assert row["date"] == date(2020, 3, 13)
    assert row["expiration"] == date(2020, 4, 17)
    assert df.schema["days_to_maturity"] == pl.Int32


# --------------------------------------------------------------------------------
# 从两种 archive 结构中查找日期
# --------------------------------------------------------------------------------


def test_day_source_reads_the_nested_day_zips(convert, tmp_path):
    """NASDAQ-100 archive 是按日期打包 zip、每个日期 zip 中再按 symbol 保存 CSV 的结构。"""
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("20200313/A/AAPL.csv", _nasdaq100_csv(convert))
        z.writestr("20200313/M/MSFT.csv", _nasdaq100_csv(convert, symbol="MSFT"))
    outer = tmp_path / "nasdaq.zip"
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("2020/20200313.zip", inner.getvalue())

    days = list(convert.DaySource(outer, "nasdaq100-minute-bars").days())
    assert [d for d, _ in days] == ["20200313"]
    assert len(days[0][1]()) == 2


def test_day_source_reads_an_extracted_options_tree(convert, tmp_path):
    """先解压包含 1.27M 个成员的 archive，读取流程仍应能正常运行。"""
    day_dir = tmp_path / "2020" / "20200313"
    day_dir.mkdir(parents=True)
    for symbol in ("AAPL", "MSFT"):
        (day_dir / f"{symbol}.csv.gz").write_bytes(gzip.compress(_options_csv(convert)))
    # macOS zip 会包含资源分叉文件组成的影子目录树，这些并非数据。
    shadow = tmp_path / "__MACOSX" / "2020" / "20200313"
    shadow.mkdir(parents=True)
    (shadow / "AAPL.csv.gz").write_bytes(b"not data")

    days = list(convert.DaySource(tmp_path, "sp500-options").days())
    assert [d for d, _ in days] == ["20200313"]
    payloads = days[0][1]()
    assert len(payloads) == 2
    assert convert.parse_sp500_options_csv(payloads[0]).height == 1


def test_day_source_reads_the_options_archive_as_algoseek_serves_it(convert, tmp_path):
    """已发布的 options zip 曾在 macOS 上重新打包，导致所有读取方都失败。

    文件被统一放在一个顶层目录下，并包含显式目录条目、__MACOSX 影子目录和 .DS_Store 文件。某一天对应的目录条目被当作该日的文件成员收集，
    读取时得到 0 字节并触发 polars NoDataError，因此转换在处理到第一天时就中止了。
    """
    archive = tmp_path / "options_daily_greeks_sp500.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("options_daily_greeks_sp500/", b"")
        z.writestr("options_daily_greeks_sp500/.DS_Store", b"\x00")
        z.writestr("__MACOSX/._options_daily_greeks_sp500", b"\x00")
        z.writestr("options_daily_greeks_sp500/2020/", b"")
        z.writestr("options_daily_greeks_sp500/2020/20200313/", b"")
        for symbol in ("AAPL", "MSFT"):
            z.writestr(
                f"options_daily_greeks_sp500/2020/20200313/{symbol}.csv.gz",
                gzip.compress(_options_csv(convert, symbol=symbol)),
            )
            z.writestr(
                f"__MACOSX/options_daily_greeks_sp500/2020/20200313/._{symbol}.csv.gz",
                b"\x00",
            )
        z.writestr("options_daily_greeks_sp500/2020/20200313/.DS_Store", b"\x00")

    days = list(convert.DaySource(archive, "sp500-options").days())
    assert [d for d, _ in days] == ["20200313"]
    payloads = days[0][1]()
    assert len(payloads) == 2
    assert all(convert.parse_sp500_options_csv(p).height == 1 for p in payloads)

    out = tmp_path / "data"
    assert convert.convert_sp500_options(archive, out, workers=1, force=False) == 0
    written = out / "equities" / "market" / "sp500" / "options" / "year=2020" / "20200313.parquet"
    assert pl.read_parquet(written).height == 2


def test_day_source_reads_an_extracted_nasdaq_tree(convert, tmp_path):
    """将 NASDAQ-100 archive 解压一层后得到的是每日 zip，而不是 CSV。

    外层 archive 是一个由多个 zip 组成的 zip，因此解压后再将 --source 指向结果目录的读取方，会得到 ``2020/20200313.zip`` 这样的目录结构。
    在该目录下 glob 搜索 CSV 不会找到任何文件，导致运行报告源目录为空。
    """
    year_dir = tmp_path / "2020"
    year_dir.mkdir()
    for day in ("20200313", "20200316"):
        with zipfile.ZipFile(year_dir / f"{day}.zip", "w") as z:
            z.writestr(f"{day}/A/AAPL.csv", _nasdaq100_csv(convert, day=day))
            z.writestr(f"{day}/M/MSFT.csv", _nasdaq100_csv(convert, symbol="MSFT", day=day))

    days = list(convert.DaySource(tmp_path, "nasdaq100-minute-bars").days())
    assert [d for d, _ in days] == ["20200313", "20200316"]
    payloads = days[0][1]()
    assert len(payloads) == 2
    assert convert.parse_nasdaq100_csv(payloads[0]).height == 2


def test_extracted_nasdaq_tree_converts_end_to_end(convert, tmp_path):
    year_dir = tmp_path / "archive" / "2020"
    year_dir.mkdir(parents=True)
    with zipfile.ZipFile(year_dir / "20200313.zip", "w") as z:
        z.writestr("20200313/A/AAPL.csv", _nasdaq100_csv(convert))

    out = tmp_path / "data"
    assert convert.convert_nasdaq100(tmp_path / "archive", out, workers=1, force=False) == 0
    written = out / "equities" / "market" / "nasdaq100" / "minute_bars" / "year=2020"
    assert (written / "month=03.parquet").is_file()


def test_day_source_rejects_a_source_that_is_neither(convert, tmp_path):
    junk = tmp_path / "notes.txt"
    junk.write_text("not an archive")
    with pytest.raises(SystemExit):
        list(convert.DaySource(junk, "sp500-options").days())


def test_the_documented_workflow_works_with_an_external_data_root(convert, tmp_path, monkeypatch):
    """当 ML4T_DATA_PATH 位于仓库之外时，先转换再构建。

    转换器始终遵循数据根目录设置；但三个构建脚本从各自所在目录解析输入和输出，因此配置外部根目录后，它们会去查找尚未写入的位置，
    并将输出放在 loader 不会读取的目录中。此测试先执行转换再构建，并断言两个阶段的产物都位于配置的根目录下。
    """
    import importlib.util

    source = tmp_path / "chains" / "2020" / "20200313"
    source.mkdir(parents=True)
    for symbol in ("AAPL", "MSFT"):
        (source / f"{symbol}.csv.gz").write_bytes(
            gzip.compress(_options_csv(convert, symbol=symbol))
        )

    data_root = tmp_path / "elsewhere"
    assert convert.convert_sp500_options(tmp_path / "chains", data_root, 1, False) == 0
    raw = data_root / "equities" / "market" / "sp500" / "options" / "year=2020" / "20200313.parquet"
    assert raw.is_file(), "the converter must write under the configured data root"

    build_py = Path(da.__file__).parent / "equities" / "market" / "sp500" / "build_options_eda.py"
    spec = importlib.util.spec_from_file_location("build_options_eda_under_test", build_py)
    build = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = build
    spec.loader.exec_module(build)

    monkeypatch.setenv("ML4T_DATA_PATH", str(data_root))
    monkeypatch.setattr(sys, "argv", ["build_options_eda.py", "--data-path", str(data_root)])
    build.main()

    built = data_root / "equities" / "market" / "sp500" / "options_eda" / "year=2020.parquet"
    assert built.is_file(), "the build script must read and write under the same root"
    # fixture 中的两个 symbol 都包含在 EDA_SYMBOLS 中，因此两行都会通过过滤。
    assert sorted(pl.read_parquet(built)["symbol"].to_list()) == ["AAPL", "MSFT"]


# --------------------------------------------------------------------------------
# 端到端流程
# --------------------------------------------------------------------------------


def test_convert_writes_the_layout_the_loader_scans(convert, tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("20200313/A/AAPL.csv", _nasdaq100_csv(convert))
    archive = tmp_path / "nasdaq.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("2020/20200313.zip", inner.getvalue())

    out = tmp_path / "data"
    assert convert.convert_nasdaq100(archive, out, workers=1, force=False) == 0

    written = out / "equities" / "market" / "nasdaq100" / "minute_bars" / "year=2020"
    assert (written / "month=03.parquet").is_file()
    # load_nasdaq100_bars() 实际采用的读取方式。
    scanned = pl.scan_parquet(written.parent / "**/*.parquet", hive_partitioning=True).collect()
    assert scanned.height == 2
    assert scanned["year"].unique().to_list() == [2020]


def test_convert_resumes_and_force_rebuilds(convert, tmp_path, capsys):
    day_dir = tmp_path / "2020" / "20200313"
    day_dir.mkdir(parents=True)
    (day_dir / "AAPL.csv.gz").write_bytes(gzip.compress(_options_csv(convert)))
    out = tmp_path / "data"

    convert.convert_sp500_options(tmp_path, out, workers=1, force=False)
    written = out / "equities" / "market" / "sp500" / "options" / "year=2020" / "20200313.parquet"
    assert written.is_file()
    first = written.stat().st_mtime_ns

    convert.convert_sp500_options(tmp_path, out, workers=1, force=False)
    assert written.stat().st_mtime_ns == first, "an existing partition must be skipped"

    convert.convert_sp500_options(tmp_path, out, workers=1, force=True)
    assert written.stat().st_mtime_ns != first, "--force must rebuild it"


def test_convert_reports_an_empty_source(convert, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert convert.convert_sp500_options(empty, tmp_path / "data", workers=1, force=False) == 1


def _nasdaq_archive(convert, path: Path, days: list[str], symbols: list[str]) -> Path:
    """模拟 AlgoSeek 提供的 archive：外层 zip 中按日各包含一个 zip。"""
    with zipfile.ZipFile(path, "w") as outer:
        for day in days:
            inner = io.BytesIO()
            with zipfile.ZipFile(inner, "w") as z:
                for symbol in symbols:
                    z.writestr(
                        f"{day}/{symbol[0]}/{symbol}.csv",
                        _nasdaq100_csv(convert, symbol=symbol, day=day),
                    )
            outer.writestr(f"{day[:4]}/{day}.zip", inner.getvalue())
    return path


def _month_path(out: Path) -> Path:
    return (
        out / "equities" / "market" / "nasdaq100" / "minute_bars" / "year=2020" / "month=03.parquet"
    )


def _staging_root(out: Path) -> Path:
    return out / "equities" / "market" / "nasdaq100" / ".minute_bars_staging"


def test_nasdaq_month_is_ordered_by_symbol_then_timestamp(convert, tmp_path):
    """每次按一批 symbols 组装整月数据，因此原先整月排序得到的顺序必须保持不变。"""
    days = ["20200311", "20200312", "20200313"]
    # symbols 数量超过单个 batch 的容量，因此组装过程必须跨越多个 batch；这里验证的是整个文件的顺序，而不是某次 write_table 调用中的顺序。
    # 输入名称按预期排序结果的逆序排列，因此若运行只保留到达顺序，测试就会失败。
    n_symbols = convert._SYMBOL_BATCH * 2 + 3
    symbols = [f"SYM{i:02d}" for i in range(n_symbols)][::-1]
    archive = _nasdaq_archive(convert, tmp_path / "n.zip", days, symbols)
    out = tmp_path / "data"
    assert convert.convert_nasdaq100(archive, out, workers=1, force=False) == 0

    df = pl.read_parquet(_month_path(out))
    assert df.equals(df.sort("symbol", "timestamp")), "not ordered by (symbol, timestamp)"
    # 每个 symbol 都应保留下来，按排序顺序连续排列：被 batch 丢弃、重复写入或拆分到两个 batch 中的 symbol 都会在此处显现。
    assert df["symbol"].unique(maintain_order=True).to_list() == sorted(symbols)
    per_symbol = df.height // n_symbols
    assert df.height == per_symbol * n_symbols
    assert df.group_by("symbol").len()["len"].to_list() == [per_symbol] * n_symbols
    assert not _staging_root(out).exists(), "staging must not outlive a finished month"


def test_nasdaq_interrupted_month_resumes_from_the_days_it_staged(convert, tmp_path, monkeypatch):
    """被终止的运行过去会丢失整个月并从头重跑，因此即使反复重试，也无法完成一个内存装不下整月数据的任务。"""
    days = ["20200311", "20200312", "20200313"]
    archive = _nasdaq_archive(convert, tmp_path / "n.zip", days, ["AAPL"])

    clean = tmp_path / "clean"
    assert convert.convert_nasdaq100(archive, clean, workers=1, force=False) == 0
    expected = pl.read_parquet(_month_path(clean))

    out = tmp_path / "resumed"
    parse_day = convert._parse_day
    parsed = 0
    interrupt_after = 2

    def counting_parse_day(*args, **kwargs):
        nonlocal parsed
        parsed += 1
        if interrupt_after is not None and parsed > interrupt_after:
            raise KeyboardInterrupt("stands in for the OOM kill")
        return parse_day(*args, **kwargs)

    monkeypatch.setattr(convert, "_parse_day", counting_parse_day)
    with pytest.raises(KeyboardInterrupt):
        convert.convert_nasdaq100(archive, out, workers=1, force=False)

    assert not _month_path(out).exists()
    staged = sorted(q.name for q in _staging_root(out).rglob("*.parquet"))
    assert staged == ["20200311.parquet", "20200312.parquet"], "the parsed days must survive"

    interrupt_after = None
    parsed = 0
    assert convert.convert_nasdaq100(archive, out, workers=1, force=False) == 0
    assert pl.read_parquet(_month_path(out)).equals(expected)
    assert parsed == 1, "a resumed run re-parses only the day it stopped on"


def test_staged_days_are_not_visible_to_the_loader(convert, tmp_path, monkeypatch):
    """load_nasdaq100_bars() 使用 hive_partitioning=True 扫描 minute_bars/**/*.parquet，因此留在其中的 staging 目录会被重新读取为数据。"""
    archive = _nasdaq_archive(convert, tmp_path / "n.zip", ["20200311", "20200312"], ["AAPL"])
    out = tmp_path / "data"

    def die_immediately(*args, **kwargs):
        raise KeyboardInterrupt("stands in for the OOM kill")

    monkeypatch.setattr(convert, "_parse_day", die_immediately)
    with pytest.raises(KeyboardInterrupt):
        convert.convert_nasdaq100(archive, out, workers=1, force=False)

    minute_bars = out / "equities" / "market" / "nasdaq100" / "minute_bars"
    assert _staging_root(out).is_dir(), "the run must have staged somewhere"
    assert list(minute_bars.rglob("*.parquet")) == []


def test_a_skipped_month_clears_staging_a_kill_left_behind(convert, tmp_path):
    """若进程在发布整月数据后、删除 staging 前被终止，就会留下永远无人收集的日文件：整月文件已存在，因此后续每次运行都会跳过它。"""
    archive = _nasdaq_archive(convert, tmp_path / "n.zip", ["20200311", "20200312"], ["AAPL"])
    out = tmp_path / "data"
    assert convert.convert_nasdaq100(archive, out, workers=1, force=False) == 0

    # 重建中断清理后可能遗留的状态。
    orphan = _staging_root(out) / "202003"
    orphan.mkdir(parents=True)
    (orphan / "20200311.parquet").write_bytes(b"stale")

    assert convert.convert_nasdaq100(archive, out, workers=1, force=False) == 0
    assert not _staging_root(out).exists(), "a skipped month must clear its staged days"
