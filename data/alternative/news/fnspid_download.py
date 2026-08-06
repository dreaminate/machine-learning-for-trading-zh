#!/usr/bin/env python3
"""从 HuggingFace 下载 FNSPID（Financial News and Stock Price Integration Dataset）。

FNSPID 收录 1999-2023 年间 4,775 家 S&P 500 成分公司的 1,570 万条金融新闻，
每条记录带有股票 ticker 与日期，可用于研究从文本信息提取市场信号的方法。

数据集：https://huggingface.co/datasets/Zihan1004/FNSPID
GitHub:  https://github.com/Zdong104/FNSPID_Financial_News_Dataset

用法：
    python fnspid_download.py                    # 下载 100 万条样本（默认）
    python fnspid_download.py --sample 500000    # 抽取 50 万篇文章
    python fnspid_download.py --sample 0         # 下载完整数据集（约 1,570 万篇）
    python fnspid_download.py --dry-run          # 仅显示将要下载的内容

依赖：
    - datasets 库：pip install datasets
    - 可连接 HuggingFace 的网络环境
"""

import argparse
import sys
from pathlib import Path

# 导入数据下载工具
from utils.downloading import atomic_write_parquet, print_section, resolve_data_dir


def main():
    parser = argparse.ArgumentParser(
        description="Download FNSPID financial news dataset from HuggingFace"
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=1_000_000,
        help="Sample N articles (default: 1,000,000; use 0 for full dataset)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be downloaded without doing it",
    )
    args = parser.parse_args()

    import polars as pl
    from datasets import load_dataset

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "alternative" / "news" / "fnspid"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 根据样本量确定文件名
    if args.sample == 0:
        output_file = output_dir / "fnspid_full.parquet"
    else:
        output_file = output_dir / f"fnspid_{args.sample // 1000}k.parquet"

    print_section("FNSPID DOWNLOAD")
    print()
    print("Dataset: Financial News and Stock Price Integration Dataset")
    print("Source:  HuggingFace (Zihan1004/FNSPID)")
    print("Content: 15.7M financial news records, 4,775 S&P 500 companies")
    print("Period:  1999-2023")
    print()
    print(f"Output:  {output_file}")
    if args.sample > 0:
        print(f"Sample:  {args.sample:,} articles (seed={args.seed})")
    else:
        print("Sample:  Full dataset (~15.7M articles)")
    print()

    if args.dry_run:
        print("[DRY RUN] Would download from HuggingFace")
        print("[DRY RUN] No files created")
        return

    print("Downloading from HuggingFace (this may take several minutes)...")
    print("Using streaming mode for reliability...")
    print()

    try:
        # 使用流式模式，提高大规模数据下载的稳定性
        ds = load_dataset("Zihan1004/FNSPID", split="train", streaming=True)

        # 收集指定数量的记录；sample=0 时收集全部记录
        records = []
        limit = args.sample if args.sample > 0 else float("inf")

        for i, record in enumerate(ds):
            if i >= limit:
                break
            records.append(record)
            if i % 100_000 == 0 and i > 0:
                print(f"  Loaded {i:,} records...")

        print(f"Downloaded {len(records):,} articles")

        # 转换为 Polars DataFrame
        df = pl.DataFrame(records)

        # 采用原子写入方式保存
        atomic_write_parquet(df, output_file)

        print()
        print(f"Success! Data saved to: {output_file}")
        print()

        # 输出数据统计
        print(f"Total articles: {len(df):,}")
        print(f"Columns: {df.columns}")
        print(f"File size: {output_file.stat().st_size / 1024 / 1024:.1f} MB")

        # 展示样本
        print("\nSample headlines:")
        for row in df.head(3).iter_rows(named=True):
            # 查找文本列
            text_col = next(
                (
                    c
                    for c in df.columns
                    if "headline" in c.lower() or "title" in c.lower() or "text" in c.lower()
                ),
                df.columns[0],
            )
            text = str(row.get(text_col, ""))[:80]
            print(f"  - {text}...")

    except Exception as e:
        print(f"ERROR: Download failed - {e}")
        print()
        print("Troubleshooting:")
        print("  1. Check internet connection")
        print("  2. Try again later (HuggingFace may be busy)")
        print("  3. Check https://huggingface.co/datasets/Zihan1004/FNSPID")
        sys.exit(1)


if __name__ == "__main__":
    main()
