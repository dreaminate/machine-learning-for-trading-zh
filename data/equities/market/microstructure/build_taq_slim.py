"""构建 ``microstructure/trade_and_quotes_slim/`` 精简数据集。

数据包含 AAPL 在 2020-03-16 的 tick 记录；该日是第 3 章两个市场微观结构 notebook
使用的暴跌交易日。同时保留前一个周五 2020-03-13，供压力发生前的对照分析使用。

输出目录结构与完整 TAQ 数据集一致，即
``symbol=AAPL/date=YYYYMMDD.parquet``，因此无需修改标准 loader。

AlgoSeek parquet 使用 zstd level 22 重新编码。在不改变 schema 和行顺序的前提下，
尽可能减小读者需要下载的数据量。

从仓库根目录运行：

    uv run python data/equities/market/microstructure/build_taq_slim.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl

SRC_DIR = Path(__file__).parent / "trade_and_quotes"
OUT_DIR = Path(__file__).parent / "trade_and_quotes_slim"

KEEP = [
    ("AAPL", "20200313"),
    ("AAPL", "20200316"),
]


def main() -> None:
    if not SRC_DIR.exists():
        msg = f"Source TAQ directory not found: {SRC_DIR}"
        raise FileNotFoundError(msg)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    total_mb = 0.0
    for symbol, date in KEEP:
        src = SRC_DIR / f"symbol={symbol}" / f"date={date}.parquet"
        if not src.exists():
            msg = f"Source file missing: {src}"
            raise FileNotFoundError(msg)
        dst = OUT_DIR / f"symbol={symbol}" / f"date={date}.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)

        df = pl.read_parquet(src)
        df.write_parquet(dst, compression="zstd", compression_level=22)

        mb = dst.stat().st_size / 1024 / 1024
        total_mb += mb
        print(f"  {symbol} {date}: {mb:.1f} MB ({len(df):,} rows)")

    print()
    print(f"Total: {total_mb:.1f} MB -> {OUT_DIR}")


if __name__ == "__main__":
    main()
