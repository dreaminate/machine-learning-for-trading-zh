#!/usr/bin/env python3
"""从 AQR Research Library 下载因子数据。

数据可免费获取，无需 API key：
https://www.aqr.com/Insights/Datasets

用法：
    python scripts/download_aqr_factors.py           # 下载核心数据集
    python scripts/download_aqr_factors.py --all     # 下载全部数据集
    python scripts/download_aqr_factors.py --dataset qmj_factors  # 下载指定数据集
"""

import argparse
import sys
from pathlib import Path

from utils.downloading import load_dotenv, resolve_data_dir


def main():
    parser = argparse.ArgumentParser(description="Download AQR factor data")
    parser.add_argument(
        "--all", action="store_true", help="Download all available datasets (16 datasets)"
    )
    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        help="Download specific dataset (e.g., qmj_factors, bab_factors)",
    )
    parser.add_argument("--list", action="store_true", help="List available datasets")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: $ML4T_DATA_PATH or repo/data)",
    )
    args = parser.parse_args()

    load_dotenv()

    import openpyxl  # noqa: F401  # 解析 Excel 文件所需
    from ml4t.data.providers.aqr import AQR_CATEGORIES, AQRFactorProvider

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "factors" / "aqr"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("AQR FACTOR DATA DOWNLOAD")
    print("=" * 60)
    print()
    print("Source: AQR Capital Management Research Library")
    print("URL: https://www.aqr.com/Insights/Datasets")
    print(f"Output: {output_dir}")
    print()

    # 列出数据集
    if args.list:
        print("Available dataset categories:")
        for category, datasets in AQR_CATEGORIES.items():
            print(f"\n  {category}:")
            for ds in datasets:
                print(f"    - {ds}")
        print()
        print("Use --dataset <name> to download specific dataset")
        print("Use --all to download everything")
        return

    # 确定需要下载的数据集
    if args.dataset:
        datasets = [args.dataset]
    elif args.all:
        # 所有类别下的全部数据集
        datasets = []
        for ds_list in AQR_CATEGORIES.values():
            datasets.extend(ds_list)
    else:
        # 默认下载每个类别中的第一个数据集
        datasets = [ds_list[0] for ds_list in AQR_CATEGORIES.values()]

    print(f"Downloading {len(datasets)} datasets to {output_dir}:")
    print()

    try:
        # 调用类方法执行下载
        output_path = AQRFactorProvider.download(
            output_path=output_dir,
            datasets=datasets,
            include_optional=args.all,
        )
        print()
        print(f"Success! Data saved to: {output_path}")

    except Exception as e:
        print(f"\nERROR: Download failed - {e}")
        print()
        print("Trying individual downloads...")
        print()

        # 批量下载失败后，逐个尝试
        provider = AQRFactorProvider(data_path=output_dir)

        success_count = 0
        for dataset in datasets:
            print(f"  {dataset}...", end=" ", flush=True)
            try:
                df = provider.fetch(dataset)
                # 保存为 parquet
                output_file = output_dir / f"{dataset}.parquet"
                df.write_parquet(output_file)
                print(f"OK ({len(df)} rows)")
                success_count += 1
            except Exception as e:
                print(f"ERROR ({e})")

        print()
        print(f"Downloaded {success_count}/{len(datasets)} datasets")

    # 检查文件是否成功生成
    parquet_files = list(output_dir.glob("*.parquet"))
    if parquet_files:
        print()
        print(f"Files created ({len(parquet_files)}):")
        for f in sorted(parquet_files):
            size_kb = f.stat().st_size / 1024
            print(f"  {f.name} ({size_kb:.1f} KB)")
    else:
        print()
        print("=" * 60)
        print("DOWNLOAD FAILED: No parquet files were created!")
        print("=" * 60)
        print()
        print("The download completed but no data was saved.")
        print("This usually means the Excel files could not be parsed.")
        print()
        print("Check that openpyxl is installed: pip install openpyxl")
        print()
        print("For help, see: data/README.md")
        sys.exit(1)


if __name__ == "__main__":
    main()
