#!/usr/bin/env python3

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from utils.downloading import (
    create_base_parser,
    load_dotenv,
    load_section,
    print_download_summary,
    print_dry_run_notice,
    print_section,
    resolve_data_dir,
    resolve_storage_path,
)


def undo_splits(panel: pl.DataFrame) -> pl.DataFrame:
    """将拆股调整后的面板还原为实际成交记录中的价格和股数。

    日期 ``d`` 的拆股会重述所有严格早于 ``d`` 的价格，因此在 ``t`` 时点
    撤销这一调整所需的因子，是所有晚于 ``t`` 的拆股比例之积。
    拆股当日价格本身已是拆股后的价格，只受之后拆股的影响。没有拆股时，Yahoo 在拆股列中写入 ``0``。

    成交额在这一操作下不变：价格乘以该因子，而成交量除以同一因子。
    因此拆股会使每股佣金失真，却不会影响成交额筛选。

    参数：
        panel: 包含 ``timestamp``、``symbol``、``close``、``volume``、``split``，
            在每个标的内部按时间戳排序。

    返回：
        撤销拆股调整后的 ``timestamp``、``symbol``、``close``、``volume``。
    """
    ratio = pl.when(pl.col("split") > 0).then(pl.col("split")).otherwise(1.0)
    return (
        panel.with_columns(ratio.alias("_ratio"))
        .with_columns(
            pl.col("_ratio")
            .reverse()
            .cum_prod()
            .reverse()
            .shift(-1, fill_value=1.0)
            .over("symbol")
            .alias("_future_splits")
        )
        .select(
            "timestamp",
            "symbol",
            close=pl.col("close") * pl.col("_future_splits"),
            volume=pl.col("volume") / pl.col("_future_splits"),
        )
        .sort(["symbol", "timestamp"])
    )


def write_unadjusted(manager) -> Path:
    """下载实际每股成交价格与成交股数。

    `etf_universe.parquet` 已对全部数据进行拆股和分红复权，适合计算收益，却不能用于美元金额计算。
    复权收盘价是在实际成交价上，按此后每次分配作除法调整得到的；
    因此，这里 SPY 首个交易日的价格为 87.23 美元，而基金实际成交价是 126.70 美元。
    以美元或股数计量的计算，例如成交额筛选、每股佣金，都会因该因子产生偏差，回溯越远偏差越大。

    两种调整都需要撤销，但 Yahoo 只帮你撤销其中一种。``auto_adjust=False`` 得到的收盘价
    仍包含所有**拆股**调整：IVW 在 2020 年进行 4:1 拆股后，此前全部历史价格变为实际成交价的四分之一；
    OIH 进行 1:20 合股后，此前价格则变为实际成交价的二十倍。
    拆股不改变成交额，因为股数反向缩放，二者乘积不变；但每股佣金会因拆股因子而失真。
    因此这里将价格乘回未来拆股的累积因子，将股数除以该因子。
    这才是两列应表达的含义：当天实际记录的成交价格，以及当天实际成交的股数。

    拆股记录读取到当前日期，而非样本结束日期，因为拆股会重述此前的历史：
    VUG 在 2026 年 4 月的 6:1 拆股，以及 PPLT 在 2026 年 5 月的 10:1 拆股，
    都改变了这个窗口内的每个价格。
    """
    import yfinance as yf

    symbols = sorted(manager.config.get_all_symbols())
    frames: list[pl.DataFrame] = []

    # 读取到今天，而非配置的结束日期：样本结束后的拆股仍会重述样本内全部价格，
    # 因此只有窗口涵盖该次拆股，调整因子才完整。
    today = (date.today() + timedelta(days=1)).isoformat()
    sample_end = date.fromisoformat(str(manager.config.end))

    for start in range(0, len(symbols), 50):
        chunk = symbols[start : start + 50]
        raw = yf.download(
            chunk,
            start=manager.config.start,
            end=today,
            auto_adjust=False,
            actions=True,
            progress=False,
            threads=False,
        )
        if raw is None or raw.empty:
            continue

        parts: list[pl.DataFrame] = []
        for field, name in (("Close", "close"), ("Volume", "volume"), ("Stock Splits", "split")):
            panel = raw[field]
            if panel.ndim != 2:
                raise TypeError(
                    f"yfinance returned a 1-D {field} for {len(chunk)} symbols; "
                    "expected one column per ticker"
                )
            # 从多级索引选出一个字段后，yfinance 将列轴命名为 "Ticker"，索引则没有名称，
            # 因此在此明确命名两者，不依赖 reset_index() 自动生成的名称。
            tidy = panel.rename_axis(index="timestamp", columns=None).reset_index()
            long = pl.from_pandas(tidy).unpivot(
                index="timestamp", variable_name="symbol", value_name=name
            )
            parts.append(long.with_columns(pl.col("timestamp").cast(pl.Datetime("us"))))

        merged = parts[0]
        for part in parts[1:]:
            merged = merged.join(part, on=["timestamp", "symbol"], how="inner")
        frames.append(merged)
        print(f"  {chunk[0]}..{chunk[-1]}: {len(chunk)} symbols")

    panel = pl.concat(frames, how="vertical").drop_nulls("close").sort(["symbol", "timestamp"])
    unadjusted = undo_splits(panel).filter(
        pl.col("timestamp") <= pl.lit(sample_end).cast(pl.Datetime("us"))
    )

    output_path = manager.config.storage_path / "etf_universe_unadjusted.parquet"
    unadjusted.write_parquet(output_path)
    return output_path


def write_dictionary(manager) -> Path:
    rows: list[dict[str, str]] = []
    for group, info in manager.config.tickers.items():
        description = info.get("description", "")
        for symbol in info.get("symbols", []):
            rows.append({"symbol": symbol, "group": group, "description": description})

    dictionary = pl.DataFrame(rows).sort(["group", "symbol"])
    output_path = manager.config.storage_path / "etf_universe_dictionary.parquet"
    dictionary.write_parquet(output_path)
    return output_path


def main() -> None:
    parser = create_base_parser("Download ETF data from Yahoo Finance")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent / "config.yaml",
        help="Path to ETF config",
    )
    parser.add_argument("--symbol", "-s", type=str, help="Download a single ETF symbol")
    parser.add_argument(
        "--update",
        action="store_true",
        help="Extend the configured end date to today and append new data",
    )
    parser.add_argument(
        "--unadjusted-only",
        action="store_true",
        help=(
            "Refresh only etf_universe_unadjusted.parquet, leaving the adjusted panel "
            "untouched. The traded close is settled history and reproduces exactly; the "
            "adjusted panel moves whenever a fund distributes, so re-downloading it "
            "restates every earlier price."
        ),
    )
    args = parser.parse_args()

    load_dotenv()

    if args.dry_run:
        print_dry_run_notice()

    from ml4t.data.etfs import ETFDataManager

    data_root = resolve_data_dir(args.data_path)
    config_path = args.config.expanduser()  # 与其他工具一致，支持 --config ~/... 写法
    manager = ETFDataManager.from_config(config_path)
    # ETFDataManager.from_config() 会以仓库目录为基准，将 storage_path 转为绝对路径，
    # 因而忽略 ML4T_DATA_PATH；将该绝对路径再传给 resolve_storage_path 也不会改变结果，因为它保留绝对路径。
    # 这里读取配置中的原始相对路径，再以选定的数据根目录重新解析，使 ETF 数据与其他
    # 数据集一同写入 $ML4T_DATA_PATH/etfs/market。crypto 与 FX 下载脚本采用相同做法。
    configured_storage = load_section(config_path, "etfs").get("storage_path")
    manager.config.storage_path = resolve_storage_path(data_root, configured_storage, "etfs")

    if args.symbol:
        manager.config.tickers = {
            "adhoc": {"description": "Ad hoc symbol", "symbols": [args.symbol]}
        }

    if args.update:
        manager.config.end = date.today().isoformat()

    output_path = manager.config.storage_path / "etf_universe.parquet"

    print_section("ETF DATA DOWNLOAD (Yahoo Finance)")
    print(f"Config: {args.config}")
    print(f"Output: {output_path}")
    print(f"Date range: {manager.config.start} to {manager.config.end}")
    print(f"Symbols: {len(manager.config.get_all_symbols())}")

    if args.dry_run:
        print_download_summary(
            {
                "symbols": len(manager.config.get_all_symbols()),
                "start_date": manager.config.start,
                "end_date": manager.config.end,
                "output_file": str(output_path),
            },
            dry_run=True,
        )
        return

    manager.config.storage_path.mkdir(parents=True, exist_ok=True)

    if args.unadjusted_only:
        print("Traded (unadjusted) close and volume, for dollar- and share-denominated screens:")
        unadjusted_path = write_unadjusted(manager)
        print(f"Written: {unadjusted_path}")
        return

    if output_path.exists() and not args.force:
        stats = manager.update()
        action = "updated"
    else:
        stats = manager.download_all(force=args.force)
        action = "downloaded"

    print("Traded (unadjusted) close and volume, for dollar- and share-denominated screens:")
    unadjusted_path = write_unadjusted(manager)
    print(f"Written: {unadjusted_path}")

    dictionary_path = write_dictionary(manager)
    metadata_path = manager.config.storage_path / "etf_universe_metadata.json"
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
        metadata["dictionary_file"] = str(dictionary_path)
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

    df = pl.read_parquet(output_path)
    print_download_summary(
        {
            "action": action,
            "rows": len(df),
            "symbols": df["symbol"].n_unique(),
            "partitions": len(stats),
            "date_range": f"{df['timestamp'].min()} to {df['timestamp'].max()}",
            "output_file": str(output_path),
            "dictionary_file": str(dictionary_path),
        }
    )


if __name__ == "__main__":
    main()
