#!/usr/bin/env python3
"""
下载 Chen-Pelger-Zhu（2020）学术资产定价数据集。

数据集包含约 120 万条股票-月份观测、46 项公司特征与月度收益。数据已完全匿名化，
不含股票标识。

来源：https://github.com/jasonzy121/Deep_Learning_Asset_Pricing
论文：《Deep Learning in Asset Pricing》（Chen, Pelger, Zhu，2020）

用法：
    python scripts/download_academic.py           # 下载全部文件
    python scripts/download_academic.py --check   # 检查已有文件
    python scripts/download_academic.py --force   # 强制重新下载

数据目录结构：
    academic/dl_asset_pricing/
    ├── RetChar.csv           # 1.1 GB，股票收益与 46 项特征
    ├── Macro.csv             # 1.8 MB，178 项宏观经济指标
    ├── char/                 # 预先划分的特征 NumPy 数组
    │   ├── Char_train.npz    # 1967-1989 (~70%)
    │   ├── Char_valid.npz    # 1990-1999 (~15%)
    │   └── Char_test.npz     # 2000-2016 (~15%)
    ├── macro/                # 预先划分的宏观 NumPy 数组
    │   ├── macro_train.npz
    │   ├── macro_valid.npz
    │   └── macro_test.npz
    └── RF/                   # 供 random forest 使用的预处理特征
        ├── RF_train_normalized_task_1.npz
        ├── RF_valid_normalized_task_1.npz
        └── RF_test_normalized_task_1.npz

说明：原始数据由 GitHub 仓库通过 Google Drive 托管。本脚本从 GitHub release
      下载；无法自动下载时提供手动操作说明。
"""

import argparse
import os
import sys
import zipfile
from pathlib import Path

from utils.downloading import resolve_data_dir

# 预期文件及其近似大小，用于校验
EXPECTED_FILES = {
    "RetChar.csv": 1_152_695_892,  # ~1.1GB
    "Macro.csv": 1_816_127,  # ~1.8MB
    "char/Char_train.npz": 332_629_190,
    "char/Char_valid.npz": 75_511_430,
    "char/Char_test.npz": 805_509_830,
    "macro/macro_train.npz": 359_850,
    "macro/macro_valid.npz": 98_490,
    "macro/macro_test.npz": 446_970,
    "RF/RF_train_normalized_task_1.npz": 332_629_190,
    "RF/RF_valid_normalized_task_1.npz": 75_511_430,
    "RF/RF_test_normalized_task_1.npz": 805_509_830,
}

# 源仓库
GITHUB_REPO = "https://github.com/jasonzy121/Deep_Learning_Asset_Pricing"

# 包含全部数据文件的 Google Drive 目录
GDRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1TrYzMUA_xLID5-gXOy_as8sH2ahLwz-l"

# 原仓库提供的 Google Drive file ID；作者更新数据后可能变化
GDRIVE_FILES = {
    "data.zip": "1nYHpJ2lNm-qDX5iq18-HaL1H6z7lPGVi",  # 主数据压缩包
}

# 来自其他来源的补充学术数据文件
ADDITIONAL_FILES = {
    "SDF-Time-Series.xlsx": {
        "url": "https://www.dropbox.com/scl/fi/6wgeg4ztoi5vu680x01eq/SDF-Time-Series.xlsx?rlkey=ehy8zaz2fh6tyq43hpf64gczh&e=1&dl=1",
        "size": 240_633,  # ~241KB
        "description": "SDF time series data (Pelger) — used for Ch14 latent factor validation",
    },
}


def download_additional_files(data_dir: Path) -> None:
    """通过直接 URL 下载补充学术数据文件。"""
    import requests

    for filename, info in ADDITIONAL_FILES.items():
        output_path = data_dir / filename
        if output_path.exists():
            print(f"  [OK] {filename} already exists")
            continue

        print(f"  Downloading {filename} ({info['description']})...")
        try:
            resp = requests.get(info["url"], stream=True, allow_redirects=True, timeout=60)
            resp.raise_for_status()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "wb") as f:
                for chunk in resp.iter_content(8192):
                    f.write(chunk)
            print(f"  [OK] {filename} ({output_path.stat().st_size:,} bytes)")
        except Exception as e:
            print(f"  [FAIL] {filename}: {e}")


def download_from_gdrive(file_id: str, output_path: Path) -> bool:
    """使用 gdown 从 Google Drive 下载文件。"""
    try:
        import gdown
    except ImportError:
        print("ERROR: gdown not installed. Run: pip install gdown")
        return False

    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"Downloading from Google Drive: {file_id}")
    print(f"  -> {output_path}")

    try:
        gdown.download(url, str(output_path), quiet=False)
        return output_path.exists()
    except Exception as e:
        print(f"ERROR: Download failed: {e}")
        return False


def extract_zip(zip_path: Path, extract_dir: Path) -> bool:
    """解压并展平嵌套 zip 目录结构。"""
    print(f"Extracting: {zip_path}")

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # 列出压缩包内容
            members = zf.namelist()
            print(f"  Archive contains {len(members)} files")

            # 先解压到临时位置
            temp_dir = extract_dir / "_temp_extract"
            temp_dir.mkdir(parents=True, exist_ok=True)
            zf.extractall(temp_dir)

            # 展平嵌套结构。发布压缩包以单一顶层目录包裹内容，例如
            # datasets/char/... 或 data/char/...；目标是让 char/... 直接位于
            # extract_dir 下。
            for root, _dirs, files in os.walk(temp_dir):
                root_path = Path(root)
                rel_root = root_path.relative_to(temp_dir)
                parts = rel_root.parts

                # 跳过 macOS 压缩包附带的 __MACOSX 目录与 resource fork
                if parts and parts[0] == "__MACOSX":
                    continue

                # 移除冗余顶层 wrapper 目录
                if parts and parts[0] in ("data", "datasets"):
                    rel_root = Path(*parts[1:]) if len(parts) > 1 else Path(".")

                for file in files:
                    if file == ".DS_Store":
                        continue
                    src = root_path / file
                    if rel_root == Path("."):
                        dst = extract_dir / file
                    else:
                        dst = extract_dir / rel_root / file
                    dst.parent.mkdir(parents=True, exist_ok=True)

                    if not dst.exists():
                        src.rename(dst)
                        print(f"  Extracted: {dst.name}")

            # 清理临时目录
            import shutil

            shutil.rmtree(temp_dir, ignore_errors=True)

        return True

    except Exception as e:
        print(f"ERROR: Extraction failed: {e}")
        return False


def verify_files(data_dir: Path) -> tuple[list[str], list[str]]:
    """检查预期文件是否存在且大小合理。"""
    found = []
    missing = []

    for filename, expected_size in EXPECTED_FILES.items():
        filepath = data_dir / filename
        if filepath.exists():
            actual_size = filepath.stat().st_size
            # 文件大小允许 1% 偏差
            if abs(actual_size - expected_size) / expected_size < 0.01:
                found.append(filename)
            else:
                print(f"  WARNING: {filename} size mismatch: {actual_size} vs {expected_size}")
                found.append(filename)  # 大小不符，但仍计入已找到文件
        else:
            missing.append(filename)

    return found, missing


def print_manual_instructions(data_dir: Path) -> None:
    """输出手动下载说明。"""
    print("\n" + "=" * 70)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("=" * 70)
    print(f"\nSource: {GITHUB_REPO}")
    print(f"Direct: {GDRIVE_FOLDER_URL}")
    print("\n1. Open the Google Drive folder link above")
    print(
        "2. Download all files (datasets.zip ~367MB, RetChar.csv ~1.1GB, Macro.csv, sample_checkpoints.zip)"
    )
    print("3. Extract zip files")
    print("4. Place files in:", data_dir)
    print("\nExpected structure after extraction:")
    print(f"  {data_dir}/")
    print("  ├── RetChar.csv         # Main characteristics + returns")
    print("  ├── Macro.csv           # Macroeconomic indicators")
    print("  ├── char/               # Pre-split numpy arrays")
    print("  ├── macro/              # Pre-split macro arrays")
    print("  └── RF/                 # Random forest features")
    print("\n5. Run this script again with --check to verify")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Download Chen-Pelger-Zhu (2020) academic asset pricing dataset"
    )
    parser.add_argument("--check", action="store_true", help="Verify existing files only")
    parser.add_argument("--force", action="store_true", help="Force re-download")
    parser.add_argument("--convert", action="store_true", help="Convert CSV to parquet format")
    parser.add_argument(
        "--data-path",
        type=Path,
        help="Override data directory (default: $ML4T_DATA_PATH or repo/data)",
    )
    args = parser.parse_args()

    # 处理 --convert 参数
    if args.convert:
        data_dir = resolve_data_dir(args.data_path)
        if convert_to_parquet(data_dir):
            return 0
        return 1

    # 确定数据目录
    data_dir = resolve_data_dir(args.data_path)

    academic_dir = data_dir / "equities" / "firm_characteristics" / "dl_asset_pricing"

    print("=" * 70)
    print("CHEN-PELGER-ZHU (2020) ACADEMIC DATASET")
    print("=" * 70)
    print(f"Target directory: {academic_dir}")
    print()

    # 检查已有文件
    found, missing = verify_files(academic_dir)

    print(f"Files found: {len(found)}/{len(EXPECTED_FILES)}")
    if found:
        for f in found:
            print(f"  [OK] {f}")
    if missing:
        print(f"\nFiles missing: {len(missing)}")
        for f in missing:
            print(f"  [FAIL] {f}")

    # 仅检查模式下直接退出
    if args.check:
        if not missing:
            print("\n[OK] All files present and verified!")
            return 0
        else:
            print(f"\n[FAIL] Missing {len(missing)} files")
            return 1

    # 若全部源文件已存在且未强制下载，则跳过下载，但仍检查 parquet 输出；只在缺失时
    # 转换，因为读取 CSV 约需处理 1.1 GB 数据。
    if not missing and not args.force:
        print("\n[OK] All source files already downloaded!")
        print("  Use --force to re-download")
        all_parquet = (
            data_dir / "equities" / "firm_characteristics" / "firm_characteristics_all.parquet"
        )
        if all_parquet.exists():
            return 0
        return 0 if convert_to_parquet(data_dir) else 1

    # 尝试自动下载
    print("\nAttempting automatic download...")
    academic_dir.mkdir(parents=True, exist_ok=True)

    try:
        import gdown
    except ImportError:
        print("gdown not available for automatic download")
        print_manual_instructions(academic_dir)
        return 1

    # 方法 1：下载完整目录，比逐文件 ID 更可靠
    print(f"Downloading from Google Drive folder: {GDRIVE_FOLDER_URL}")
    print("  ~1.5 GB across 4 files (RetChar.csv ~1.1 GB) — per-file progress below.")
    try:
        # 注意：不要传 remaining_ok；gdown 6.x 已移除该参数，继续传入会触发
        # TypeError，并中止原本可正常工作的目录下载。
        gdown.download_folder(GDRIVE_FOLDER_URL, output=str(academic_dir), quiet=False)
    except Exception as e:
        print(f"Folder download failed: {e}")

    # 若 datasets.zip 存在则解压
    datasets_zip = academic_dir / "datasets.zip"
    if datasets_zip.exists():
        if extract_zip(datasets_zip, academic_dir):
            datasets_zip.unlink(missing_ok=True)

    # 若 sample_checkpoints.zip 存在则解压
    checkpoints_zip = academic_dir / "sample_checkpoints.zip"
    if checkpoints_zip.exists():
        if extract_zip(checkpoints_zip, academic_dir):
            checkpoints_zip.unlink(missing_ok=True)

    # 下载 SDF 时间序列等补充文件
    print("\nDownloading additional academic data files...")
    download_additional_files(academic_dir)

    # 校验后将 RetChar.csv 转换为 parquet splits
    found, missing = verify_files(academic_dir)
    if not missing:
        print("\n[OK] Download and extraction complete!")
        return 0 if convert_to_parquet(data_dir) else 1

    # 方法 2：回退到逐文件下载
    print("\nFolder download incomplete, trying single-file download...")
    zip_path = academic_dir / "data.zip"
    if download_from_gdrive(GDRIVE_FILES["data.zip"], zip_path) and extract_zip(
        zip_path, academic_dir
    ):
        found, missing = verify_files(academic_dir)
        if not missing:
            print("\n[OK] Download and extraction complete!")
            zip_path.unlink(missing_ok=True)
            return 0 if convert_to_parquet(data_dir) else 1

    print(f"\nWARNING: {len(missing)} files still missing after download attempts")
    print_manual_instructions(academic_dir)
    return 1


def convert_to_parquet(data_dir: Path) -> bool:
    """将 RetChar.csv 转换为带 train/test split 的 parquet。

    split 边界与 Chen-Pelger-Zhu 论文一致：
    - train：1967-1989，约占 70%；
    - valid：1990-1999，约占 15%；为简化使用并入 test；
    - test：2000-2016，约占 15%。
    """
    import polars as pl

    dl_dir = data_dir / "equities" / "firm_characteristics" / "dl_asset_pricing"
    output_dir = data_dir / "equities" / "firm_characteristics"

    retchar_path = dl_dir / "RetChar.csv"
    if not retchar_path.exists():
        print(f"ERROR: RetChar.csv not found at {retchar_path}")
        return False

    print("\nConverting RetChar.csv to parquet format...")
    print(f"  Reading {retchar_path}...")

    # 读取 CSV，字段包括 DATE、RET 与 46 项特征
    df = pl.read_csv(retchar_path)
    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")

    # 日期以 YYYYMMDD 整数格式保存
    df = df.with_columns(
        pl.col("Date").cast(pl.Utf8).str.to_date("%Y%m%d").alias("date"),
        pl.col("Date").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int32).alias("year"),
    )

    # 创建 splits
    train_df = df.filter(pl.col("year") < 1990)
    test_df = df.filter(pl.col("year") >= 2000)

    # 删除辅助字段
    train_df = train_df.drop(["Date", "year"])
    test_df = test_df.drop(["Date", "year"])
    all_df = df.drop(["Date", "year"])

    # 保存 parquet 文件
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "firm_characteristics_train.parquet"
    test_path = output_dir / "firm_characteristics_test.parquet"
    all_path = output_dir / "firm_characteristics_all.parquet"

    train_df.write_parquet(train_path)
    test_df.write_parquet(test_path)
    all_df.write_parquet(all_path)

    print("  Created:")
    print(
        f"    firm_characteristics_train.parquet: {len(train_df):,} rows ({train_path.stat().st_size / 1e6:.1f} MB)"
    )
    print(
        f"    firm_characteristics_test.parquet: {len(test_df):,} rows ({test_path.stat().st_size / 1e6:.1f} MB)"
    )
    print(
        f"    firm_characteristics_all.parquet: {len(all_df):,} rows ({all_path.stat().st_size / 1e6:.1f} MB)"
    )

    return True


if __name__ == "__main__":
    sys.exit(main())
