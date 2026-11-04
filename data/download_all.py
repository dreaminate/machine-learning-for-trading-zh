#!/usr/bin/env python3
"""
下载全部 ML4T 数据集。

用法：
    python download_all.py           # 下载免费核心数据集
    python download_all.py --all     # 下载全部数据，包括付费数据
    python download_all.py --update  # 将可更新数据集更新至当前日期
    python download_all.py --estimate-only  # 仅显示费用估算

数据集：
  免费（无需 API 密钥）：
    - ETF 标的池（Yahoo Finance）- 案例主数据
    - 加密资产溢价指数（Binance Public）- 案例主数据
    - 外汇货币对（Yahoo Finance）
    - Fama-French 因子（Ken French Library）
    - AQR 因子（AQR Research）

  免费（需要免费 API 密钥）：
    - 美国国债收益率（FRED）
    - 美国股票（NASDAQ Data Link）- 已冻结，截至 2018 年
    - Yahoo S&P 500（生存者偏差演示）

  付费：
    - CME 期货（Databento，新账户有 125 美元免费额度）
    - NASDAQ ITCH（下载量 5-6 GB）

更新模式：
    ``--update`` 将所有可更新数据集从配置的结束日期，例如 2025-12-31，延伸到
    当前日期。2026 年及以后可用该选项获取策略所需的最新数据。

    可更新：ETF、加密资产、宏观、外汇、FF 因子、AQR 因子。
    已冻结：美国股票（截至 2018 年）、AlgoSeek（许可快照）。
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from utils.downloading import load_dotenv, resolve_data_dir

# 脚本名到新目录结构路径的映射
DOWNLOAD_SCRIPTS = {
    # 各资产类别市场数据
    "etfs.py": "etfs/market/download.py",
    "crypto.py": "crypto/market/download.py",
    "cme_futures.py": "futures/market/download.py",
    "fx_pairs.py": "fx/market/download.py",
    "us_equities.py": "equities/market/us_equities/download.py",
    "mbo_data.py": "equities/market/microstructure/mbo_download.py",
    "nasdaq_itch.py": "equities/market/microstructure/nasdaq_itch_download.py",
    "iex_hist.py": "equities/market/microstructure/iex_download.py",
    # 持仓数据
    "cot.py": "futures/positioning/cot_download.py",
    "institutional_13f.py": "equities/positioning/13f_download.py",
    "sec_form4.py": "equities/positioning/form4_download.py",
    # 基本面数据：SEC 申报文件与 XBRL
    "sec_filings.py": "equities/fundamentals/filings_download.py",
    "sec_xbrl.py": "equities/fundamentals/xbrl_download.py",
    # 独立打包数据集
    "firm_characteristics.py": "equities/firm_characteristics/download.py",
    # 跨资产宏观与因子数据
    "macro.py": "macro/download.py",
    "ff_factors.py": "factors/ff_download.py",
    "aqr_factors.py": "factors/aqr_download.py",
    # 预测市场
    "prediction_markets.py": "prediction_markets/download.py",
    # 另类数据：跨资产第三方数据
    "fnspid.py": "alternative/news/fnspid_download.py",
    "bloomberg_news.py": "alternative/news/bloomberg_download.py",
    "onchain.py": "crypto/onchain/download.py",
}


def run_download_script(script_name: str, extra_args: list | None = None) -> bool:
    """从对应数据集目录运行下载脚本。"""
    # 将旧脚本名映射到新路径
    relative_path = DOWNLOAD_SCRIPTS.get(script_name, script_name)
    script_path = Path(__file__).parent / relative_path
    if not script_path.exists():
        print(f"  Script not found: {script_path}")
        return False

    cmd = [sys.executable, str(script_path)]
    if extra_args:
        cmd.extend(extra_args)

    result = subprocess.run(cmd, cwd=str(Path(__file__).parent))
    return result.returncode == 0


def download_etfs(data_path: Path, force: bool = False):
    """从 Yahoo Finance 下载免费 ETF 数据。"""
    print("\n" + "=" * 60)
    print("ETF UNIVERSE (Free - Yahoo Finance)")
    print("=" * 60)

    extra_args = ["--data-path", str(data_path)]
    if force:
        extra_args.append("--force")
    return run_download_script("etfs.py", extra_args)


def download_crypto(data_path: Path, force: bool = False):
    """从 Binance Public 下载免费的加密永续合约与溢价指数。"""
    print("\n" + "=" * 60)
    print("CRYPTO PERPS + PREMIUM (Free - Binance Public)")
    print("=" * 60)

    extra_args = ["--data-path", str(data_path)]
    if force:
        extra_args.append("--force")
    return run_download_script("crypto.py", extra_args)


def download_macro(data_path: Path, _force: bool = False):
    """从 FRED 下载宏观指标。"""
    print("\n" + "=" * 60)
    print("MACRO INDICATORS (FRED - requires free API key)")
    print("=" * 60)

    return run_download_script("macro.py", ["--data-path", str(data_path)])


def download_fx(data_path: Path):
    """从 OANDA 下载外汇数据。"""
    print("\n" + "=" * 60)
    print("FX PAIRS (OANDA - requires free API key)")
    print("=" * 60)

    return run_download_script("fx_pairs.py", ["--data-path", str(data_path)])


def download_ff_factors(data_path: Path):
    """下载免费的 Fama-French 因子，无需 API 密钥。"""
    print("\n" + "=" * 60)
    print("FAMA-FRENCH FACTORS (Free - Ken French Library)")
    print("=" * 60)

    return run_download_script("ff_factors.py", ["--data-path", str(data_path)])


def download_aqr_factors(data_path: Path):
    """下载免费的 AQR 因子，无需 API 密钥。"""
    print("\n" + "=" * 60)
    print("AQR FACTORS (Free - AQR Research)")
    print("=" * 60)

    return run_download_script("aqr_factors.py", ["--data-path", str(data_path)])


def download_firm_characteristics(data_path: Path):
    """下载 Chen-Pelger-Zhu 公司特征免费学术数据集。

    下载脚本获取约 1.5 GB 的 Google Drive 目录，并在同一步骤将 RetChar.csv
    转换为 parquet，无需另行执行 ``--convert``。
    """
    print("\n" + "=" * 60)
    print("FIRM CHARACTERISTICS (Free - Chen-Pelger-Zhu academic dataset)")
    print("=" * 60)
    print("  Largest free dataset: ~1.5 GB download (RetChar.csv is ~1.1 GB)")
    print("  followed by a ~1.1 GB CSV -> parquet conversion.")
    print("  Duration depends on your bandwidth (typically a few minutes).")
    print("  Per-file download progress is shown below.")
    print("  Skip with:  python data/download_all.py --skip-firm-characteristics")
    print("=" * 60)

    return run_download_script("firm_characteristics.py", ["--data-path", str(data_path)])


def download_us_equities(data_path: Path):
    """从 NASDAQ Data Link 下载美国股票数据，需要免费 API 密钥。"""
    print("\n" + "=" * 60)
    print("US EQUITIES (NASDAQ Data Link - requires free API key)")
    print("=" * 60)

    return run_download_script("us_equities.py", ["--output", str(data_path / "equities")])


def download_yahoo_sp500(data_path: Path):
    """下载 Yahoo S&P 500 数据，供生存者偏差演示使用。"""
    print("\n" + "=" * 60)
    print("YAHOO S&P 500 (For survivorship bias demonstration)")
    print("=" * 60)

    return run_download_script("etfs.py", ["--sp500-only", "--data-path", str(data_path)])


def download_futures(data_path: Path, estimate_only: bool = False):
    """从 Databento 下载付费期货数据并合并。"""
    print("\n" + "=" * 60)
    print("CME FUTURES (Databento - requires API key, $125 free credit)")
    print("=" * 60)

    previous_data_path = os.environ.get("ML4T_DATA_PATH")
    os.environ["ML4T_DATA_PATH"] = str(data_path)
    try:
        extra_args = ["--max-cost", "125"]
        if estimate_only:
            extra_args.append("--estimate-only")
        return run_download_script("cme_futures.py", extra_args)
    finally:
        if previous_data_path is None:
            os.environ.pop("ML4T_DATA_PATH", None)
        else:
            os.environ["ML4T_DATA_PATH"] = previous_data_path


def download_prediction_markets(data_path: Path):
    """从 Kalshi 与 Polymarket 下载免费预测市场数据。"""
    print("\n" + "=" * 60)
    print("PREDICTION MARKETS (Free - Kalshi + Polymarket)")
    print("=" * 60)

    return run_download_script("prediction_markets.py", ["--data-path", str(data_path)])


def download_cot(data_path: Path):
    """下载公开免费的 CFTC 交易者持仓报告（Commitment of Traders）数据，无需 API 密钥。"""
    print("\n" + "=" * 60)
    print("CFTC COT (Free - Commitment of Traders)")
    print("=" * 60)

    return run_download_script("cot.py", ["--data-path", str(data_path)])


def download_itch(data_path: Path):
    """下载 5-6 GB 的 NASDAQ ITCH 样本数据。"""
    print("\n" + "=" * 60)
    print("NASDAQ ITCH SAMPLE (5-6 GB - for Chapter 4 microstructure)")
    print("=" * 60)

    return run_download_script("nasdaq_itch.py", ["--data-path", str(data_path)])


def update_datasets(data_path: Path) -> dict:
    """
    将全部可更新数据集更新到当前日期。

    将数据延伸到配置结束日期之后，例如 2025-12-31 之后；跳过冻结数据集，
    包括截至 2018 年的美国股票和 AlgoSeek 许可快照。

    返回：
        数据集名称到成功状态的字典。
    """
    from datetime import date

    today = date.today().isoformat()
    print("\n" + "=" * 60)
    print(f"UPDATE MODE - Extending datasets to {today}")
    print("=" * 60)
    print("\nUpdateable datasets:")
    print("  - ETF Universe (Yahoo Finance)")
    print("  - Crypto Premium (Binance Public)")
    print("  - Macro/Treasury (FRED)")
    print("  - FX Pairs (OANDA/Yahoo)")
    print("  - Fama-French Factors")
    print("  - AQR Factors")
    print("  - CFTC Commitment of Traders")
    print("\nFrozen datasets (skipped):")
    print("  - US Equities (ends 2018)")
    print("  - AlgoSeek data (licensed snapshots)")
    print()

    results = {}

    # 更新 ETF
    print("\n[1/7] Updating ETF Universe...")
    args_list = ["--data-path", str(data_path), "--update"]
    results["ETFs"] = run_download_script("etfs.py", args_list)

    # 更新加密资产数据
    print("\n[2/7] Updating Crypto Premium...")
    args_list = ["--data-path", str(data_path), "--update"]
    results["Crypto"] = run_download_script("crypto.py", args_list)

    # 更新宏观数据（FRED）
    print("\n[3/7] Updating Macro (FRED)...")
    args_list = ["--data-path", str(data_path), "--update"]
    results["Macro"] = run_download_script("macro.py", args_list)

    # 更新外汇数据
    print("\n[4/7] Updating FX Pairs...")
    args_list = ["--data-path", str(data_path), "--update"]
    results["FX"] = run_download_script("fx_pairs.py", args_list)

    # 更新 Fama-French 因子
    print("\n[5/7] Updating Fama-French Factors...")
    args_list = ["--data-path", str(data_path)]
    results["Fama-French"] = run_download_script("ff_factors.py", args_list)

    # 更新 AQR 因子
    print("\n[6/7] Updating AQR Factors...")
    args_list = ["--data-path", str(data_path)]
    results["AQR"] = run_download_script("aqr_factors.py", args_list)

    # 更新 COT，重新获取至当前年份
    print("\n[7/7] Updating CFTC Commitment of Traders...")
    args_list = ["--data-path", str(data_path)]
    results["CFTC COT"] = run_download_script("cot.py", args_list)

    return results


def write_report(path: Path | None, results: dict[str, bool], *, mode: str) -> None:
    """记录获取了哪些数据集，供无法读取打印摘要的调用方使用。

    否则，当运行日志不可用时，只剩退出码，却没有数据集名称；
    单个来源失败（可等待其恢复的中断）就会与全部来源失败（需要我们修复的网络出口问题）看起来一样。
    """
    if path is None:
        return
    failed = sorted(name for name, ok in results.items() if not ok)
    payload = {
        "mode": mode,
        "datasets": dict(results),
        "failed": failed,
        "completed": sum(results.values()),
        "total": len(results),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nPer-dataset result written to: {path}")


def main():
    parser = argparse.ArgumentParser(description="Download all ML4T datasets")
    parser.add_argument(
        "--all", action="store_true", help="Download all datasets including paid/large ones"
    )
    parser.add_argument(
        "--free-only", action="store_true", help="Only download free datasets (no API keys needed)"
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Update all datasets to present (extend beyond configured end date)",
    )
    parser.add_argument(
        "--estimate-only", action="store_true", help="Show cost estimates for paid datasets"
    )
    parser.add_argument(
        "--force", action="store_true", help="Force re-download even if data exists"
    )
    parser.add_argument(
        "--skip-firm-characteristics",
        action="store_true",
        help="Skip the large (~1.5 GB) firm-characteristics academic dataset",
    )
    # 默认为 None，使 resolve_data_dir() 按文档优先级解析：显式 --data-path >
    # ML4T_DATA_PATH 环境变量 > <repo>/data。若此处默认值非 None，会被视为显式
    # CLI 参数并覆盖环境变量。
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Data storage location (default: ML4T_DATA_PATH, else <repo>/data/)",
    )
    # 哪个数据集失败就是诊断所需的全部信息，而打印摘要只存在于调用方日志中。
    # CI 日志无法获取时，只剩退出码而没有名称，因此应将逐数据集结果写到调用方能读取的位置。
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Write a JSON per-dataset result to this path",
    )
    args = parser.parse_args()

    # 加载环境变量
    load_dotenv()

    # 路径解析中 ML4T_DATA_PATH 作为标准环境变量优先
    data_path = resolve_data_dir(args.data_path)

    print("=" * 60)
    print("ML4T DATA DOWNLOAD")
    print("=" * 60)
    print(f"Data path: {data_path}")

    # 确定运行模式
    if args.update:
        mode = "update"
    elif args.all:
        mode = "all"
    elif args.free_only:
        mode = "free-only"
    else:
        mode = "core"
    print(f"Mode:        {mode}")

    # 提前提示体量较大的免费数据集，使读者了解后续下载量
    if mode in ("core", "free-only", "all") and not args.skip_firm_characteristics:
        print(
            "\nHeads-up: this run includes the firm-characteristics academic dataset\n"
            "          (~1.5 GB download + a ~1.1 GB CSV -> parquet conversion).\n"
            "          Skip it with:  --skip-firm-characteristics"
        )

    # 创建数据目录
    data_path.mkdir(parents=True, exist_ok=True)

    # 单独处理更新模式
    if args.update:
        results = update_datasets(data_path)

        # 汇总
        print("\n" + "=" * 60)
        print("UPDATE SUMMARY")
        print("=" * 60)
        for name, success in results.items():
            status = "[OK]" if success else "[FAIL]"
            print(f"  {status} {name}")

        total_success = sum(results.values())
        total = len(results)
        print(f"\nUpdated: {total_success}/{total} datasets")

        if total_success < total:
            print("\nNote: Some datasets may require API keys:")
            print("  FRED_API_KEY   - for Macro data")
            print("  OANDA_API_KEY  - for FX data (optional, uses Yahoo fallback)")
        write_report(args.report, results, mode="update")
        return 0 if total_success == total else 1

    results = {}

    # === 核心数据集，始终下载 ===
    print("\n" + "=" * 60)
    print("CORE DATASETS (Case Studies)")
    print("=" * 60)
    results["ETFs"] = download_etfs(data_path, args.force)
    results["Crypto"] = download_crypto(data_path, args.force)
    results["Prediction Markets"] = download_prediction_markets(data_path)
    results["CFTC COT"] = download_cot(data_path)

    # === 免费数据集，无需 API 密钥 ===
    print("\n" + "=" * 60)
    print("FACTOR DATA (Free, no API key)")
    print("=" * 60)
    results["Fama-French"] = download_ff_factors(data_path)
    results["AQR"] = download_aqr_factors(data_path)
    if args.skip_firm_characteristics:
        print("\n" + "=" * 60)
        print("FIRM CHARACTERISTICS - skipped (--skip-firm-characteristics)")
        print("=" * 60)
        print("  ~1.5 GB academic dataset (Chen-Pelger-Zhu). Fetch it later with:")
        print("    python data/equities/firm_characteristics/download.py")
        print("=" * 60)
    else:
        results["Firm Characteristics"] = download_firm_characteristics(data_path)

    # === 免费数据集，需要 API 密钥 ===
    if not args.free_only:
        print("\n" + "=" * 60)
        print("DATASETS REQUIRING FREE API KEY")
        print("=" * 60)
        results["Macro (FRED)"] = download_macro(data_path, args.force)
        results["FX"] = download_fx(data_path)

        if args.all:
            results["US Equities"] = download_us_equities(data_path)
            results["Yahoo S&P500"] = download_yahoo_sp500(data_path)

    # === 付费或大体量数据集 ===
    if args.all:
        print("\n" + "=" * 60)
        print("PAID / LARGE DATASETS")
        print("=" * 60)
        results["Futures"] = download_futures(data_path, args.estimate_only)

        # ITCH 体量为 5-6 GB，仅在显式请求时下载
        print("\nNote: ITCH sample data (5-6 GB) not included in --all")
        print("      Run separately: python equities/nasdaq_itch_download.py")

    # 汇总
    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)
    for name, success in results.items():
        status = "[OK]" if success else "[FAIL]"
        print(f"  {status} {name}")

    total_success = sum(results.values())
    total = len(results)
    print(f"\nCompleted: {total_success}/{total} datasets")

    if total_success < total:
        print("\nTo fix failures:")
        print("  1. Ensure ml4t-data is installed: pip install ml4t-data")
        print("  2. Set required API keys in .env file (see .env.example)")
        print("  3. Re-run this script")

    print("\nAdditional datasets available:")
    print(
        "  python data/equities/market/us_equities/download.py          # Historical equities (1962-2018)"
    )
    print(
        "  python data/equities/market/microstructure/nasdaq_itch_download.py  # Tick data (5-6 GB)"
    )
    print(
        "  data/equities/market/microstructure/MBO_DOWNLOAD.md          # MBO tick data (Databento, manual)"
    )

    write_report(args.report, results, mode=mode)

    # 调用方请求的任何数据未获取成功时，以非零状态退出。
    # 如果打印 [FAIL] 却以 0 退出，只检查状态而不读摘要的脚本、CI 任务和读者
    # 就无法区分部分下载与完整下载；尤其是加密数据下载会因 Binance 限流而失败。
    return 0 if total_success == total else 1


if __name__ == "__main__":
    sys.exit(main())
