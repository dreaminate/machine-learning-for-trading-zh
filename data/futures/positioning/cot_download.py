#!/usr/bin/env python3
"""下载 CFTC Commitment of Traders（COT，交易者持仓报告）数据。

CFTC 每周发布一次 COT 报告：持仓截面取自周二，报告于周五公布。报告按交易者类型
拆分期货持仓；金融期货包括 dealer、asset manager 和 leveraged money，商品期货
包括 commercial 和 managed money。该数据免费，可用于构造市场情绪和持仓因子。

本脚本通过 ``ml4t.data.cot.COTFetcher`` 获取各品种的面板数据；该接口封装了
``cot_reports`` 库。每个品种单独写入一个 parquet 文件：
``$ML4T_DATA_PATH/futures/positioning/cot/{product}.parquet``。
``data/futures/loader.py`` 中的 ``load_cot()`` 负责读取这些文件。

``$ML4T_DATA_PATH/futures/positioning/cot/`` 下的输出结构如下：

    {PRODUCT}.parquet    每个品种代码对应一个 parquet 文件，例如 ES.parquet

数据结构如下，不同报告类型的列可能略有差异：

    product              交易所品种代码（ES、CL、GC 等）
    report_type          该行数据所属的 CFTC 报告类型
    report_date          周二持仓截面日期
    open_interest        总持仓量
    <trader>_long        各类交易者的多头持仓
    <trader>_short       各类交易者的空头持仓
    <trader>_net         各类交易者的净持仓，即多头减空头

用法：

    # 默认：下载 PRODUCT_MAPPINGS 中的全部品种，时间范围为 2020 年至当年
    python data/futures/positioning/cot_download.py

    # 仅下载指定品种
    python data/futures/positioning/cot_download.py --products ES,NQ,CL,GC

    # 扩大年份范围
    python data/futures/positioning/cot_download.py --start-year 2010 --end-year 2024

    # 覆盖输出根目录
    python data/futures/positioning/cot_download.py --data-path /tmp/ml4t-data
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ml4t.data.cot import PRODUCT_MAPPINGS, COTConfig, COTFetcher

from utils.downloading import resolve_data_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download CFTC Commitment of Traders data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--products",
        type=str,
        default=None,
        help=(
            "Comma-separated product codes (default: all in PRODUCT_MAPPINGS). "
            f"Available: {', '.join(sorted(PRODUCT_MAPPINGS.keys()))}"
        ),
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=2020,
        help="First calendar year to fetch (default: 2020)",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=None,
        help="Last calendar year to fetch (default: current year)",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Override output root (default: $ML4T_DATA_PATH)",
    )
    args = parser.parse_args()

    if args.products:
        products = [p.strip().upper() for p in args.products.split(",") if p.strip()]
        unknown = [p for p in products if p not in PRODUCT_MAPPINGS]
        if unknown:
            print(f"ERROR: unknown product code(s): {', '.join(unknown)}")
            print(f"Available: {', '.join(sorted(PRODUCT_MAPPINGS.keys()))}")
            return 1
    else:
        products = sorted(PRODUCT_MAPPINGS.keys())

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "futures" / "positioning" / "cot"
    output_dir.mkdir(parents=True, exist_ok=True)

    config = COTConfig(
        products=products,
        start_year=args.start_year,
        end_year=args.end_year,
        storage_path=output_dir,
    )
    fetcher = COTFetcher(config)

    print()
    print(f"Output:       {output_dir}")
    print(f"Years:        {config.start_year}–{config.end_year}")
    print(f"Products:     {len(products)} ({', '.join(products)})")
    print()

    written = 0
    empty = 0
    failed: list[str] = []
    for i, product in enumerate(products, 1):
        print(f"  [{i}/{len(products)}] {product}…", end="", flush=True)
        try:
            df = fetcher.fetch_product(product)
        except Exception as e:
            failed.append(product)
            print(f" FAILED ({e})")
            continue

        if df.is_empty():
            empty += 1
            print(" no rows returned")
            continue

        out_path = output_dir / f"{product}.parquet"
        df.write_parquet(out_path)
        written += 1
        print(f" {len(df):,} rows → {out_path.name}")

    print()
    print(f"Wrote:        {written} parquet(s)")
    if empty:
        print(f"Empty:        {empty} product(s) returned no rows")
    if failed:
        print(f"Failed:       {len(failed)} — {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
