"""Build ``sp500/options_eda/year=YYYY.parquet`` — source files for the
Chapter 2 option-chain, Greeks, continuous-maturity, and Chapter 8
cross-instrument feature notebooks.

- Symbols: AAPL, MSFT, GOOGL, AMZN, JPM, BA, XOM, KO (8 S&P 500
  constituents across sectors and IV regimes)
- Dates: 2019-2020, partitioned by year so readers can download one year
  at a time
- Schema: full raw AlgoSeek option chain (all Greeks + IV diagnostics)

Run from repo root:

    uv run python data/equities/market/sp500/build_options_eda.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl

from utils.downloading import resolve_data_dir


def sp500_data_dir(data_path: Path | None = None) -> Path:
    """加载函数读取该数据集的位置。

    不能使用 ``Path(__file__).parent``：转换器写入 ``$ML4T_DATA_PATH`` 下，
    读者可能将它指向仓库外部。若构建脚本以自身目录为基准，就会在错误位置查找，
    并将输出留在加载函数根本不会读取的位置。
    """
    return resolve_data_dir(data_path) / "equities" / "market" / "sp500"


EDA_SYMBOLS = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "BA", "XOM", "KO"]
EDA_YEARS = [2019, 2020]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH or repo/data)",
    )
    args = parser.parse_args()

    base = sp500_data_dir(args.data_path)
    RAW_DIR = base / "options"
    OUT_DIR = base / "options_eda"

    if not RAW_DIR.exists():
        msg = f"Raw options directory not found: {RAW_DIR}"
        raise FileNotFoundError(msg)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Building SP500 options EDA subset")
    print(f"  Source: {RAW_DIR}")
    print(f"  Output: {OUT_DIR}/year=YYYY.parquet")
    print(f"  Symbols: {EDA_SYMBOLS}")
    print(f"  Years: {EDA_YEARS}")
    print("=" * 60)

    overall = time.time()
    total_rows = 0
    total_mb = 0.0
    for year in EDA_YEARS:
        t0 = time.time()
        # 读者可能只转换了档案的一部分。没有期权链的年份应跳过，
        # 好过抛出只显示文件匹配模式的 Polars 数据结构错误；
        # build_options_straddles_raw.py 已采用相同做法。
        if not list(RAW_DIR.glob(f"year={year}/*.parquet")):
            print(f"\n[{year}] No converted chains — skipping")
            continue
        df = (
            pl.scan_parquet(RAW_DIR / f"year={year}/*.parquet", hive_partitioning=True)
            .filter(pl.col("symbol").is_in(EDA_SYMBOLS))
            .collect()
            .sort(["symbol", "date", "expiration", "call_put", "strike"])
        )
        out_path = OUT_DIR / f"year={year}.parquet"
        df.write_parquet(out_path, compression="zstd", compression_level=22, statistics=True)
        size_mb = out_path.stat().st_size / 1024 / 1024
        total_rows += len(df)
        total_mb += size_mb
        print(
            f"  {year}: {len(df):,} rows, {df['symbol'].n_unique()} symbols, "
            f"{size_mb:.1f} MB, {time.time() - t0:.0f}s"
        )

    print()
    print(f"Total: {total_rows:,} rows, {total_mb:.1f} MB, {time.time() - overall:.0f}s")


if __name__ == "__main__":
    main()
