#!/usr/bin/env python3
"""从 Ken French Data Library 下载 Fama-French 因子数据。

数据可免费获取，无需 API key：
https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html

用法：
    uv run python data/factors/ff_download.py               # 下载本书所需的核心数据集
    uv run python data/factors/ff_download.py --all         # 下载全部频率下的所有数据集
    uv run python data/factors/ff_download.py --dataset ff5 --frequency daily
"""

import argparse
import sys
from itertools import product
from pathlib import Path

from utils.downloading import load_dotenv, resolve_data_dir

# 本书正文与案例研究实际使用的数据集。
# 显式列出这些组合，确保直接运行 `python data/factors/ff_download.py` 即可生成
# 各章 notebook 与案例分析所需的全部文件。
BOOK_ESSENTIALS = [
    ("ff3", "daily"),
    ("ff3", "monthly"),
    ("ff5", "daily"),
    ("ff5", "monthly"),
    ("mom", "daily"),
    ("mom", "monthly"),
]


def main():
    parser = argparse.ArgumentParser(description="Download Fama-French factor data")
    parser.add_argument(
        "--all", action="store_true", help="Download all available datasets (70+ datasets)"
    )
    parser.add_argument(
        "--dataset", "-d", type=str, help="Download specific dataset (e.g., ff3, ff5, mom)"
    )
    parser.add_argument("--list", action="store_true", help="List available datasets")
    parser.add_argument(
        "--frequency",
        "-f",
        type=str,
        default=None,
        choices=["monthly", "daily", "weekly"],
        help="Data frequency. Default: book essentials cover both daily and monthly.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH or repo/data)",
    )
    args = parser.parse_args()

    load_dotenv()

    from ml4t.data.providers.fama_french import FF_CATEGORIES, FamaFrenchProvider

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "factors" / "fama-french"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("FAMA-FRENCH FACTOR DATA DOWNLOAD")
    print("=" * 60)
    print()
    print("Source: Ken French Data Library")
    print("URL: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html")
    print(f"Output: {output_dir}")
    print()

    # 初始化 provider，并将输出目录同时用作缓存目录
    provider = FamaFrenchProvider(cache_path=output_dir, use_cache=True)

    # 列出数据集
    if args.list:
        print("Available dataset categories:")
        for category, datasets in FF_CATEGORIES.items():
            print(f"\n  {category}:")
            for ds in datasets[:5]:  # 仅显示前 5 项
                print(f"    - {ds}")
            if len(datasets) > 5:
                print(f"    ... and {len(datasets) - 5} more")
        print()
        print("Use --dataset <name> to download specific dataset")
        print("Use --all to download everything")
        return

    # 构建 `(dataset, frequency)` 任务列表
    if args.dataset:
        frequencies = [args.frequency] if args.frequency else ["daily", "monthly"]
        jobs = [(args.dataset, freq) for freq in frequencies]
    elif args.all:
        all_datasets = [d for ds_list in FF_CATEGORIES.values() for d in ds_list]
        frequencies = [args.frequency] if args.frequency else ["daily", "monthly"]
        jobs = list(product(all_datasets, frequencies))
    else:
        # 默认下载本书核心数据；若指定 --frequency，则只使用该频率
        if args.frequency:
            unique_datasets = list(dict.fromkeys(ds for ds, _ in BOOK_ESSENTIALS))
            jobs = [(d, args.frequency) for d in unique_datasets]
        else:
            jobs = list(BOOK_ESSENTIALS)

    print(f"Downloading {len(jobs)} (dataset, frequency) pairs:")
    print()

    success_count = 0
    for dataset, frequency in jobs:
        print(f"  {dataset} [{frequency}]...", end=" ", flush=True)
        try:
            df = provider.fetch(dataset, frequency=frequency)
            print(f"OK ({len(df)} rows)")
            success_count += 1
        except Exception as e:
            print(f"ERROR ({e})")

    print()
    print(f"Downloaded {success_count}/{len(jobs)} pairs")
    print(f"Data saved to: {output_dir}")
    print()

    # 列出已保存文件
    parquet_files = list(output_dir.glob("*.parquet"))
    if parquet_files:
        print(f"Files created ({len(parquet_files)}):")
        for f in sorted(parquet_files)[:10]:
            size_kb = f.stat().st_size / 1024
            print(f"  {f.name} ({size_kb:.1f} KB)")
        if len(parquet_files) > 10:
            print(f"  ... and {len(parquet_files) - 10} more")

    if success_count < len(jobs):
        sys.exit(1)


if __name__ == "__main__":
    main()
