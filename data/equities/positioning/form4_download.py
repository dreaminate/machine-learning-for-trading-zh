#!/usr/bin/env python3
"""从 EDGAR 下载 SEC Form 4 内部人交易申报文件。

内部人交易发生后，Form 4 必须在两个工作日内提交。该表格是体量较小的 XML 文档，
包含发行人、申报持有人以及一条或多条交易记录，是识别知情交易活动的重要另类数据源。

本脚本下载原始 XML 申报文件，供第 4 章 NB 03
（`03_sec_form4_insider_transactions.py`）直接演示 XML 文本解析，不经过中间转换。

脚本使用 edgartools 访问 EDGAR。SEC/EDGAR 数据属于公有领域。

用法：
    # 单个股票代码，下载最近 20 份申报文件
    python data/equities/positioning/form4_download.py --ticker TSLA --count 20

    # 多个股票代码，每个下载 10 份申报文件
    python data/equities/positioning/form4_download.py --ticker TSLA,AAPL,MSFT --count 10

    # 下载指定股票代码的全部可用 Form 4
    python data/equities/positioning/form4_download.py --ticker TSLA --count 0

输出：
    $ML4T_DATA_PATH/equities/positioning/form4/<TICKER>/<accession>.xml

    每个文件包含一份 Form 4 主 XML 文档。再次运行时会跳过磁盘上已有的申报文件。

依赖与要求：
    - edgartools，由 `uv sync` 安装
    - EDGAR_IDENTITY：在仓库根目录 `.env` 的对应行填写你自己的姓名和邮箱。
      SEC 要求每个请求提供真实的 User-Agent。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# 导入 utils 会将 .env 加载到 os.environ，EDGAR_IDENTITY 就保存在其中。
from utils.downloading import print_section, resolve_data_dir


def download_form4_for_ticker(
    symbol: str,
    output_dir: Path,
    count: int,
    rate_limit_s: float = 0.2,
    verbose: bool = False,
) -> tuple[int, int]:
    """下载单个股票代码的 Form 4 申报文件。

    将原始 XML 写入 `output_dir/<TICKER>/<accession>.xml`，返回
    `(newly_written, already_on_disk)` 文件数量元组。
    """
    from edgar import Company

    try:
        company = Company(symbol)
    except Exception as e:
        print(f"  {symbol}: company lookup failed — {e}")
        return (0, 0)

    try:
        filings = company.get_filings(form="4", amendments=False)
    except Exception as e:
        print(f"  {symbol}: get_filings failed — {e}")
        return (0, 0)

    ticker_dir = output_dir / symbol.upper()
    ticker_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    seen = 0

    for filing in filings:
        if count > 0 and seen >= count:
            break
        seen += 1

        accession = filing.accession_no.replace("-", "")
        out_path = ticker_dir / f"{accession}.xml"

        if out_path.exists():
            skipped += 1
            if verbose:
                print(f"    {accession}: already on disk")
            continue

        try:
            content = filing.xml()
        except Exception as e:
            if verbose:
                print(f"    {accession}: filing.xml() failed — {e}")
            continue

        if not content:
            if verbose:
                print(f"    {accession}: empty XML")
            continue

        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="ignore")

        out_path.write_text(content)
        written += 1
        if verbose:
            print(f"    wrote {out_path.name} ({len(content):,} chars)")

        time.sleep(rate_limit_s)

    return (written, skipped)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download SEC Form 4 insider-transaction filings from EDGAR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--ticker",
        required=True,
        help="Ticker(s), comma-separated (e.g., TSLA or TSLA,AAPL,MSFT)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Max filings per ticker (default: 20; 0 = all available)",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Override ML4T_DATA_PATH (default: environment value)",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=0.2,
        help="Seconds between EDGAR requests (default: 0.2s per SEC policy)",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    tickers = [t.strip().upper() for t in args.ticker.split(",") if t.strip()]
    if not tickers:
        print("ERROR: --ticker produced an empty list")
        return 1

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "equities" / "positioning" / "form4"
    output_dir.mkdir(parents=True, exist_ok=True)

    print_section(f"SEC FORM 4 DOWNLOAD — {len(tickers)} ticker(s)")
    print()
    print(f"Tickers:  {', '.join(tickers)}")
    print(f"Count:    {args.count} per ticker" if args.count > 0 else "Count:    all available")
    print(f"Output:   {output_dir}")
    print()

    # SEC 要求每个请求提供真实的 User-Agent，并将流量归于其中声明的身份，
    # 因此这里使用读者自己的身份，而不是硬编码的身份。
    try:
        from edgar import set_identity
    except ImportError:
        print("ERROR: edgartools not installed. Run: uv sync")
        return 1

    identity = os.environ.get("EDGAR_IDENTITY", "").strip()
    if not identity:
        print(
            "ERROR: EDGAR_IDENTITY is not set. The SEC requires a real User-Agent\n"
            "(your name and email) on every EDGAR request and blocks placeholder\n"
            "addresses. It is free and needs no account: put your own name and\n"
            "email on the EDGAR_IDENTITY= line of .env in the repository root,\n"
            "        EDGAR_IDENTITY=Jane Doe jane@example.org\n"
            "or export it in this shell before re-running."
        )
        return 1
    set_identity(identity)

    t0 = time.time()
    total_written = 0
    total_skipped = 0

    for i, symbol in enumerate(tickers, start=1):
        print(f"[{i}/{len(tickers)}] {symbol}")
        written, skipped = download_form4_for_ticker(
            symbol,
            output_dir,
            args.count,
            rate_limit_s=args.rate_limit,
            verbose=args.verbose,
        )
        total_written += written
        total_skipped += skipped
        print(f"  -> {written} new, {skipped} already on disk")

    elapsed = time.time() - t0
    print_section("COMPLETE")
    print(f"New filings:  {total_written}")
    print(f"Already there: {total_skipped}")
    print(f"Output:       {output_dir}")
    print(f"Time:         {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
