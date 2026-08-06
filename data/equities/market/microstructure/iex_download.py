#!/usr/bin/env python3
"""
下载用于市场微观结构分析的 IEX HIST 市场数据。

IEX 按 T+1 提供免费历史市场数据，滚动覆盖最近 12 个月。无需 API key，但使用时
必须注明来源。

可用 feed：
- TOPS：Top of Book（Best Bid/Offer），文件较小，仅适用于 BBO 分析；
- DEEP：Depth of Book，包含完整价位深度，重建 LOB 时必须使用。

文件大小：高成交量交易日约 5-10 GB，低成交量交易日约 150-500 MB。

用法：
    python iex_hist.py --list                    # 列出可用日期
    python iex_hist.py --smallest                # 下载最小的可用文件
    python iex_hist.py --date 20241220           # 下载指定日期
    python iex_hist.py --date 20241220 --deep    # 下载完整深度 DEEP 数据

来源说明（必须保留）：
    数据由 IEX 免费提供。访问或使用 IEX Historical Data 即表示同意其使用条款：
    https://www.iexexchange.io/legal/hist-data-terms
"""

import argparse
import sys
from pathlib import Path

import requests

from utils.downloading import (
    create_base_parser,
    load_dotenv,
    print_download_summary,
    print_dry_run_notice,
    print_section,
    resolve_data_dir,
)

# IEX HIST API endpoint，通过浏览器检查发现。该 endpoint 未正式公开，可能变更；
# 若调用失败，请从以下页面手动下载：
# https://iextrading.com/trading/market-data/#hist-download
HIST_API_URL = "https://iextrading.com/api/1.0/hist"

# 访问 API 所需 headers
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
    "Referer": "https://iextrading.com/trading/market-data/",
}


def get_available_dates() -> dict:
    """
    获取全部可用 HIST 文件目录。

    返回
    -------
    将日期字符串映射到可用 feed 列表的字典。
    """
    response = requests.get(HIST_API_URL, headers=HEADERS, timeout=30)
    response.raise_for_status()
    return response.json()


def find_smallest_file(feed: str = "TOPS", max_size_mb: int = 500) -> dict | None:
    """
    查找用于测试的最小可用文件。

    参数
    ----------
    feed : str
        ``'TOPS'`` 或 ``'DEEP'``。
    max_size_mb : int
        最大文件大小，单位为 MB。

    返回
    -------
    包含 date、size_mb、link 的字典；没有合适文件时返回 None。
    """
    catalog = get_available_dates()

    candidates = []
    for date, entries in catalog.items():
        for entry in entries:
            if entry["feed"] == feed:
                size_mb = int(entry["size"]) / 1e6
                if 50 < size_mb < max_size_mb:  # 跳过空文件和过小文件
                    candidates.append({"date": date, "size_mb": size_mb})

    if not candidates:
        return None

    return min(candidates, key=lambda x: x["size_mb"])


def download_hist_file(
    date: str,
    feed: str = "TOPS",
    data_dir: Path = None,
    force: bool = False,
    dry_run: bool = False,
) -> Path | None:
    """
    下载指定日期的 IEX HIST pcap 文件。

    参数
    ----------
    date : str
        YYYYMMDD 格式的日期。
    feed : str
        ``'DEEP'`` 表示完整深度；``'TOPS'`` 表示 top-of-book，文件较小。
    data_dir : Path
        保存下载文件的目录。
    force : bool
        即使文件已存在也重新下载。
    dry_run : bool
        只显示待下载内容，不执行下载。

    返回
    -------
    已下载文件的 Path；dry_run 时返回 None。
    """
    feed = feed.upper()
    if feed not in ["TOPS", "DEEP"]:
        raise ValueError("feed must be 'TOPS' or 'DEEP'")

    # 获取目录以取得下载链接
    catalog = get_available_dates()

    if date not in catalog:
        available = sorted(catalog.keys())
        print(f"ERROR: No data available for {date}")
        print(f"Available date range: {available[0]} to {available[-1]}")
        sys.exit(1)

    # 查找匹配的 feed 记录
    entries = catalog[date]
    target = next((e for e in entries if e["feed"] == feed), None)

    if not target:
        available = [e["feed"] for e in entries]
        print(f"ERROR: No {feed} feed for {date}. Available: {available}")
        sys.exit(1)

    # 构造本地文件名
    filename = f"{date}_IEXTP1_{feed}{target['version']}.pcap.gz"
    local_path = data_dir / filename

    size_mb = int(target["size"]) / 1e6

    if local_path.exists() and not force:
        print(f"File already exists: {local_path}")
        print("Use --force to re-download")
        return local_path

    if dry_run:
        print(f"Would download: {filename}")
        print(f"  Size: {size_mb:.0f} MB")
        print(f"  Destination: {local_path}")
        return None

    # 显示进度并下载
    print(f"Downloading {feed} for {date} ({size_mb:.0f} MB)...")

    response = requests.get(target["link"], headers=HEADERS, stream=True, timeout=300)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    downloaded = 0

    with open(local_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total_size:
                    pct = downloaded / total_size * 100
                    print(f"\r  Progress: {downloaded / 1e6:.1f}MB ({pct:.0f}%)", end="")

    print(f"\n  Saved to: {local_path}")
    return local_path


def main():
    parser = create_base_parser("Download IEX HIST market data")
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available dates and file sizes",
    )
    parser.add_argument(
        "--smallest",
        action="store_true",
        help="Download smallest available file (good for testing)",
    )
    parser.add_argument(
        "--date",
        "-d",
        type=str,
        help="Date to download (YYYYMMDD format)",
    )
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Download DEEP (full depth) instead of TOPS (BBO only)",
    )
    parser.add_argument(
        "--max-size-mb",
        type=int,
        default=500,
        help="Maximum file size in MB for --smallest (default: 500)",
    )
    args = parser.parse_args()

    load_dotenv()

    print_section("IEX HIST DATA DOWNLOAD")
    print()
    print("Source: IEX Exchange (Free)")
    print("URL: https://iextrading.com/trading/market-data/")
    print()
    print("Attribution: Data provided for free by IEX.")
    print("Terms: https://www.iexexchange.io/legal/hist-data-terms")
    print()

    # 确定 feed 类型
    feed = "DEEP" if args.deep else "TOPS"
    print(f"Feed: {feed}")

    if args.dry_run:
        print_dry_run_notice()

    # 列出可用日期
    if args.list:
        print("\nFetching catalog...")
        catalog = get_available_dates()
        dates = sorted(catalog.keys())

        print(f"\nAvailable dates: {len(dates)}")
        print(f"Range: {dates[0]} to {dates[-1]}")
        print()

        # 显示近期日期及文件大小
        print("Recent files:")
        for date in dates[-10:]:
            entries = catalog[date]
            for entry in entries:
                size_mb = int(entry["size"]) / 1e6
                print(f"  {date} {entry['feed']:4s} v{entry['version']} - {size_mb:,.0f} MB")

        return

    # 查找最小文件
    if args.smallest:
        print(f"\nFinding smallest {feed} file (max {args.max_size_mb} MB)...")
        smallest = find_smallest_file(feed, args.max_size_mb)

        if not smallest:
            print(f"ERROR: No {feed} files found under {args.max_size_mb} MB")
            sys.exit(1)

        print(f"Found: {smallest['date']} ({smallest['size_mb']:.0f} MB)")
        args.date = smallest["date"]

    # 下载指定日期
    if not args.date:
        print("\nERROR: Specify --date, --smallest, or --list")
        parser.print_help()
        sys.exit(1)

    # 解析数据目录
    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "equities" / "market" / "microstructure" / "iex" / feed.lower()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output: {output_dir}")

    # 下载
    result = download_hist_file(
        date=args.date,
        feed=feed,
        data_dir=output_dir,
        force=args.force,
        dry_run=args.dry_run,
    )

    if result and not args.dry_run:
        print_download_summary(
            {
                "date": args.date,
                "feed": feed,
                "file": result.name,
                "size_mb": result.stat().st_size / 1e6,
            }
        )

        print("\nNext steps:")
        print("  1. Parse the pcap file using iex_parser library")
        print("  2. See Chapter 3 notebook: iex_lob_reconstruction")
        print("  3. Use load_iex_hist() from data")


if __name__ == "__main__":
    main()
