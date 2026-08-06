#!/usr/bin/env python3
"""
从 DataBento 下载 Market-By-Order（MBO）tick 数据，作为 API 替代路径。

建议读者优先采用同目录 ``MBO_DOWNLOAD.md`` 中的手动 Download Center 流程。
本脚本作为替代方案，供已经配置 ``DATABENTO_API_KEY`` 且偏好程序化下载的用户使用。

来源：DataBento API（XNAS.ITCH 数据集）
目标：$ML4T_DATA_PATH/equities/market/microstructure/market_by_order/{SYMBOL}/{DATE}.parquet

MBO 数据提供 NASDAQ ITCH feed 中的逐订单消息，包括新增、撤销、成交、修改与交易。
这是粒度最高的市场数据，用于订单簿重建和微观结构分析。

随书数据覆盖 NVDA 的 10 个交易日，即 2024-11-04 至 2024-11-15；这也是脚本默认值。

用法：
    # 必须先估算费用
    uv run python data/equities/market/microstructure/mbo_download.py --estimate-only

    # 下载默认数据：NVDA，截至 2024-11-15 的 10 个交易日
    uv run python data/equities/market/microstructure/mbo_download.py

    # 覆盖标的或日期
    uv run python data/equities/market/microstructure/mbo_download.py --symbols NVDA --dates 20241104 20241105
    uv run python data/equities/market/microstructure/mbo_download.py --symbols NVDA --start 2024-11-04 --end 2024-11-15

    # 列出本地已有数据
    uv run python data/equities/market/microstructure/mbo_download.py --status

费用：
    MBO 数据每标的每日约 0.45-0.50 美元。默认的单标的 10 日切片约需 5 美元，
    低于 Databento 新账户 125 美元免费额度。

需要：``DATABENTO_API_KEY`` 环境变量。
"""

import argparse
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from utils.downloading import (
    databento_acknowledge,
    databento_estimate_only_notice,
    load_dotenv,
    patch_databento_symbology,
    print_section,
    resolve_data_dir,
)

# 默认配置；第 3 章 notebook 仅使用 NVDA
DEFAULT_SYMBOLS = ["NVDA"]
DEFAULT_DAYS = 10  # 默认下载的交易日数量


def get_trading_dates(start_date: str, end_date: str) -> list[str]:
    """生成起止日期之间的交易日列表，仅包含工作日。"""
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")

    dates = []
    current = start
    while current <= end:
        # 跳过周末
        if current.weekday() < 5:
            dates.append(current.strftime("%Y%m%d"))
        current += timedelta(days=1)

    return dates


def estimate_cost(symbols: list[str], dates: list[str]) -> dict:
    """估算下载费用。"""
    # MBO 数据每标的每日约 0.45-0.50 美元
    cost_per_symbol_day = 0.50
    total_symbol_days = len(symbols) * len(dates)
    estimated_cost = total_symbol_days * cost_per_symbol_day

    return {
        "symbols": symbols,
        "dates": dates,
        "num_symbols": len(symbols),
        "num_days": len(dates),
        "total_symbol_days": total_symbol_days,
        "estimated_cost_usd": estimated_cost,
        "cost_per_symbol_day_usd": cost_per_symbol_day,
    }


def download_mbo_data(
    symbols: list[str],
    dates: list[str],
    output_dir: Path,
    force: bool = False,
) -> dict:
    """从 DataBento 下载 MBO 数据。

    返回：
        包含下载结果的字典。
    """
    import databento as db

    # 修补 databento 0.72.0 symbology 问题：entry["asset"] 转为 entry["symbol"]
    patch_databento_symbology()

    api_key = os.getenv("DATABENTO_API_KEY")
    if not api_key:
        print("ERROR: DATABENTO_API_KEY environment variable not set")
        print("       Get API key at: https://databento.com")
        sys.exit(1)

    client = db.Historical(api_key)

    results = {
        "downloaded": 0,
        "skipped": 0,
        "failed": 0,
        "total_rows": 0,
        "files": [],
        "errors": [],
    }

    for symbol in symbols:
        symbol_dir = output_dir / symbol
        symbol_dir.mkdir(parents=True, exist_ok=True)

        for date in dates:
            output_file = symbol_dir / f"{date}.parquet"

            if output_file.exists() and not force:
                print(f"  Skipping {symbol}/{date} (exists)")
                results["skipped"] += 1
                continue

            try:
                print(f"  Downloading {symbol}/{date}...", flush=True)

                # 转换为 API 要求的日期格式
                date_str = f"{date[:4]}-{date[4:6]}-{date[6:8]}"

                # 请求数据
                data = client.timeseries.get_range(
                    dataset="XNAS.ITCH",
                    schema="mbo",
                    symbols=[symbol],
                    start=f"{date_str}T00:00:00",
                    end=f"{date_str}T23:59:59",
                )

                # 通过 databento 直接保存为 parquet
                data.to_parquet(output_file)

                import polars as pl

                n_records = pl.scan_parquet(output_file).select(pl.len()).collect().item()

                if n_records > 0:
                    results["downloaded"] += 1
                    results["total_rows"] += n_records
                    results["files"].append(str(output_file))
                    print(f"    Saved {n_records:,} records to {output_file.name}")
                else:
                    output_file.unlink(missing_ok=True)
                    print(f"    No data for {symbol}/{date}")
                    results["skipped"] += 1

            except Exception as e:
                print(f"    ERROR: {e}")
                results["failed"] += 1
                results["errors"].append(f"{symbol}/{date}: {e}")

    return results


def show_status(output_dir: Path) -> None:
    """显示已有 MBO 数据状态。"""
    if not output_dir.exists():
        print("No MBO data downloaded yet.")
        print(f"Expected location: {output_dir}")
        return

    import polars as pl

    symbols = [d.name for d in output_dir.iterdir() if d.is_dir()]
    if not symbols:
        print("No MBO data downloaded yet.")
        return

    print(f"MBO data directory: {output_dir}")
    print()

    for symbol in sorted(symbols):
        symbol_dir = output_dir / symbol
        files = sorted(symbol_dir.glob("*.parquet"))

        if not files:
            continue

        # 获取总记录数与日期区间
        total_rows = 0
        dates = []
        for f in files:
            try:
                df = pl.read_parquet(f)
                total_rows += len(df)
                dates.append(f.stem)
            except Exception:
                pass

        if dates:
            print(f"{symbol}:")
            print(f"  Files: {len(files)}")
            print(f"  Rows: {total_rows:,}")
            print(f"  Dates: {min(dates)} to {max(dates)}")


def main():
    parser = argparse.ArgumentParser(
        description="Download DataBento MBO tick data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # ALWAYS estimate cost first
    uv run python data/equities/market/microstructure/mbo_download.py --estimate-only

    # Download defaults (NVDA, 10 trading days ending 2024-11-15)
    uv run python data/equities/market/microstructure/mbo_download.py

    # Override symbols or dates
    uv run python data/equities/market/microstructure/mbo_download.py --symbols NVDA --dates 20241104 20241105
    uv run python data/equities/market/microstructure/mbo_download.py --symbols NVDA --start 2024-11-04 --end 2024-11-15

    # Show existing local data
    uv run python data/equities/market/microstructure/mbo_download.py --status

Cost:
    MBO data costs approximately $0.50 per symbol per day.
    Default 10-day NVDA slice is about $5. The manual workflow in
    MBO_DOWNLOAD.md is usually easier for this one-off slice.
        """,
    )

    parser.add_argument(
        "--symbols",
        nargs="+",
        default=DEFAULT_SYMBOLS,
        help=f"Symbols to download (default: {DEFAULT_SYMBOLS})",
    )
    parser.add_argument(
        "--dates",
        nargs="+",
        help="Specific dates to download (YYYYMMDD format)",
    )
    parser.add_argument(
        "--start",
        help="Start date for date range (YYYY-MM-DD format)",
    )
    parser.add_argument(
        "--end",
        help="End date for date range (YYYY-MM-DD format)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_DAYS,
        help=f"Number of trading days to download if no dates specified (default: {DEFAULT_DAYS})",
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Show cost estimate without downloading",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show status of existing data",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if data exists",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        help="Override data directory (default: $ML4T_DATA_PATH)",
    )

    args = parser.parse_args()

    # 加载环境变量
    load_dotenv()

    # 解析路径
    data_dir = resolve_data_dir(args.data_path)
    output_dir = data_dir / "equities" / "market" / "microstructure" / "market_by_order"

    # 处理 --status
    if args.status:
        print_section("MBO DATA STATUS")
        show_status(output_dir)
        return

    # 确定日期
    if args.dates:
        dates = args.dates
    elif args.start and args.end:
        dates = get_trading_dates(args.start, args.end)
    else:
        # 默认使用近期日期往前 N 个交易日，默认基准为 2024 年 11 月
        end = datetime(2024, 11, 15)
        start = end - timedelta(days=args.days * 2)  # 为周末预留日历日
        dates = get_trading_dates(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        dates = dates[-args.days :]  # 取最近 N 个交易日

    symbols = args.symbols

    print_section("DATABENTO MBO DATA DOWNLOAD")
    print(f"Data directory: {data_dir}")
    print(f"Output: {output_dir}")
    print(f"Symbols: {symbols}")
    print(f"Dates: {dates[0]} to {dates[-1]} ({len(dates)} days)")
    print()

    # 费用估算
    estimate = estimate_cost(symbols, dates)
    estimated_cost = estimate["estimated_cost_usd"]

    print("Cost Estimate:")
    print(f"  Symbols: {estimate['num_symbols']}")
    print(f"  Days: {estimate['num_days']}")
    print(f"  Total symbol-days: {estimate['total_symbol_days']}")
    print(f"  Estimated cost: ${estimated_cost:.2f}")
    print()

    # 使用 --estimate-only 时显示详细说明并退出
    if args.estimate_only:
        databento_estimate_only_notice(estimated_cost)
        return

    # 付费下载前要求显式确认
    if not databento_acknowledge(estimated_cost, force=args.force):
        print("Download cancelled.")
        return

    # 下载
    print_section("DOWNLOADING")
    results = download_mbo_data(symbols, dates, output_dir, force=args.force)

    # 汇总
    print_section("SUMMARY")
    print(f"Downloaded: {results['downloaded']}")
    print(f"Skipped: {results['skipped']}")
    print(f"Failed: {results['failed']}")
    print(f"Total rows: {results['total_rows']:,}")

    if results["errors"]:
        print("\nErrors:")
        for error in results["errors"][:5]:
            print(f"  {error}")

    print(f"\nData stored in: {output_dir}")


if __name__ == "__main__":
    main()
