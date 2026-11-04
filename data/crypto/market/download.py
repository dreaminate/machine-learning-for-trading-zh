#!/usr/bin/env python3

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from utils.downloading import (
    atomic_write_parquet,
    create_base_parser,
    flatten_group_values,
    load_dotenv,
    load_section,
    print_download_summary,
    print_dry_run_notice,
    print_section,
    resolve_data_dir,
    resolve_storage_path,
    save_dataset_profile,
)


def write_dictionary(storage_path: Path, groups: dict[str, dict[str, object]]) -> Path:
    rows: list[dict[str, str]] = []
    for group, info in groups.items():
        description = str(info.get("description", ""))
        for symbol in info.get("symbols", []):
            rows.append({"symbol": str(symbol), "group": group, "description": description})

    output_path = storage_path / "crypto_dictionary.parquet"
    pl.DataFrame(rows).sort(["group", "symbol"]).write_parquet(output_path)
    return output_path


def save_partitioned(df: pl.DataFrame, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for symbol in df["symbol"].unique().sort().to_list():
        symbol_path = root / f"symbol={symbol}" / "data.parquet"
        symbol_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_parquet(df.filter(pl.col("symbol") == symbol), symbol_path)


def combine_existing(output_path: Path, new_df: pl.DataFrame) -> pl.DataFrame:
    if not output_path.exists():
        return new_df.sort(["symbol", "timestamp"])

    existing = pl.read_parquet(output_path).with_columns(
        pl.col("timestamp").cast(pl.Datetime("ms"))
    )
    incoming = new_df.with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))
    return (
        pl.concat([existing, incoming], how="vertical_relaxed")
        .unique(subset=["symbol", "timestamp"], keep="last", maintain_order=True)
        .sort(["symbol", "timestamp"])
    )


def missing_symbols(
    df: pl.DataFrame, symbols: list[str], failed: list[str], *, updating: bool
) -> list[str]:
    """找出本次运行未交付的请求标的。

    普通运行应根据合并后的数据集判断，而非根据本次请求失败的标的判断：
    combine_existing() 会将重试结果合并到此前运行已经写入的数据中，
    因此某标的即使重试失败，也可能仍然存在；若按本次请求失败项报告，
    就会把实际完整的下载判为失败。

    --update 则相反。按设计，每个标的都已在磁盘上，因此存在与否并不能证明时间窗口是否已延伸；
    此时，请求失败项才恰好对应未到达的数据。
    """
    present = set() if df.is_empty() else set(df["symbol"].unique().to_list())
    absent = {s for s in symbols if s not in present}
    if updating:
        absent |= {s for s in failed if s in symbols}
    return sorted(absent)


def _empty_response_note(output_path: Path, force: bool) -> str:
    """说明没有获取到任何数据时接下来如何处理。"""
    if force:
        return "--force replaces rather than merges, so there is nothing to fall back to."
    if not output_path.exists():
        return "Nothing has been downloaded before either."
    return "Falling back to what is already on disk."


def get_update_start(
    output_path: Path,
    end_date: str,
    interval_hours: int,
    symbols: list[str] | None = None,
    configured_start: str | None = None,
) -> str | None:
    """确定增量更新的起点，使每个标的的数据都能补齐。

    取各标的最后时间戳中的*最早值*，而非整个数据集的最大时间戳。
    先前更新只完成一部分时，两者就会不同：成功标的拥有数据集最大时间戳，
    从那里开始会跳过失败标的留下的缺口，永远无法补齐，却仍报告成功。
    提前开始的代价是重新获取已更新标的的部分行，combine_existing() 会按 (symbol, timestamp) 去重。

    文件中完全缺失的标的没有任何历史，而不只是近期有缺口，因此窗口必须从
    *configured_start* 重新开始；否则只会获取尾部数据，却因该标的已出现而报告成功。
    """
    if not output_path.exists():
        return None

    per_symbol = pl.read_parquet(output_path).group_by("symbol").agg(pl.col("timestamp").max())
    if per_symbol.is_empty():
        return None

    if symbols and configured_start:
        present = set(per_symbol["symbol"].to_list())
        if any(s not in present for s in symbols):
            return None if configured_start > end_date else configured_start

    last_ts = per_symbol["timestamp"].min()
    if last_ts is None:
        return None

    start_date = (last_ts + timedelta(hours=interval_hours)).date().isoformat()
    return None if start_date > end_date else start_date


def clamp_date_range(df: pl.DataFrame, start_date: str, end_date: str) -> pl.DataFrame:
    return df.filter(
        pl.col("timestamp")
        .dt.date()
        .is_between(pl.lit(start_date).str.to_date(), pl.lit(end_date).str.to_date(), closed="both")
    )


def download_perps(
    provider,
    symbols: list[str],
    start_date: str,
    end_date: str,
) -> tuple[pl.DataFrame, list[str]]:
    # provider 支持时采用并行下载，速度快 3-10 倍
    if hasattr(provider, "fetch_ohlcv_multi_parallel"):
        print(f"  Fetching {len(symbols)} symbols in parallel...", flush=True)
        df = provider.fetch_ohlcv_multi_parallel(
            symbols=symbols,
            start=start_date,
            end=end_date,
            frequency="hourly",
            max_concurrent=5,
        )
        if df.is_empty():
            return pl.DataFrame(), symbols
        fetched = set(df["symbol"].unique().to_list())
        failed = [s for s in symbols if s not in fetched]
        print(f"  OK ({len(df):,} rows, {len(fetched)} symbols, {len(failed)} failed)")
        return df, failed

    # 不支持并行接口时回退到串行下载
    frames: list[pl.DataFrame] = []
    failed: list[str] = []
    for symbol in symbols:
        print(f"  {symbol}...", end=" ", flush=True)
        try:
            df = provider.fetch_ohlcv(symbol, start=start_date, end=end_date, frequency="hourly")
            if df.is_empty():
                print("EMPTY")
                failed.append(symbol)
                continue
            df = df.with_columns(pl.lit(symbol).alias("symbol"))
            frames.append(df)
            print(f"OK ({len(df):,} rows)")
        except Exception as exc:
            print(f"ERROR ({exc})")
            failed.append(symbol)

    return (pl.concat(frames, how="vertical_relaxed") if frames else pl.DataFrame(), failed)


def download_premium(
    provider,
    symbols: list[str],
    start_date: str,
    end_date: str,
    interval: str,
) -> tuple[pl.DataFrame, list[str]]:
    # 多标的并行下载，速度快 3-10 倍
    print(f"  Fetching {len(symbols)} symbols in parallel...", flush=True)
    df = provider.fetch_premium_index_multi_parallel(
        symbols=symbols,
        start=start_date,
        end=end_date,
        interval=interval,
        max_concurrent=5,
    )
    if df.is_empty():
        return pl.DataFrame(), symbols

    fetched = set(df["symbol"].unique().to_list())
    failed = [s for s in symbols if s not in fetched]
    print(f"  OK ({len(df):,} rows, {len(fetched)} symbols, {len(failed)} failed)")
    return df, failed


def main() -> None:
    parser = create_base_parser("Download crypto perpetual futures and premium index data")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent / "config.yaml",
        help="Path to crypto config",
    )
    parser.add_argument("--symbol", "-s", type=str, help="Download a single symbol")
    parser.add_argument("--premium", action="store_true", help="Download premium index only")
    parser.add_argument("--perps", action="store_true", help="Download perpetual OHLCV only")
    parser.add_argument(
        "--update",
        action="store_true",
        help="Extend the configured end date to today and append new rows",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Exit 0 even if symbols are missing (keeps what arrived; re-run to retry them)",
    )
    args = parser.parse_args()

    load_dotenv()

    if args.dry_run:
        print_dry_run_notice()

    from ml4t.data.providers.binance_public import BinancePublicProvider

    config = load_section(args.config, "crypto")
    data_root = resolve_data_dir(args.data_path)
    storage_path = resolve_storage_path(data_root, config.get("storage_path"), "crypto")

    symbol_groups = config.get("symbols", {})
    symbols = (
        [args.symbol.upper()] if args.symbol else flatten_group_values(symbol_groups, "symbols")
    )
    end_date = date.today().isoformat() if args.update else str(config.get("end", "2025-12-31"))
    download_perps_flag = args.perps or not args.premium
    download_premium_flag = args.premium or not args.perps

    outputs = config.get("outputs", {})
    perps_cfg = config.get("perps", {})
    perps_start = str(perps_cfg.get("start", config.get("start", "2020-01-01")))
    perps_end = date.today().isoformat() if args.update else str(perps_cfg.get("end", end_date))
    premium_start = str(config.get("start", "2020-01-01"))
    premium_end = end_date
    premium_interval = str(config.get("interval", "8h"))
    premium_file = str(outputs.get("premium_file", "premium_index_8h.parquet"))
    perps_template = str(outputs.get("perps_file_template", "perps_{frequency}.parquet"))

    print_section("CRYPTO DATA DOWNLOAD (Binance Public)")
    print(f"Config: {args.config}")
    print(f"Output: {storage_path}")
    print(f"Symbols: {len(symbols)}")
    print(f"Premium window: {premium_start} to {premium_end}")
    print(f"Perps window: {perps_start} to {perps_end}")

    if args.dry_run:
        print_download_summary(
            {
                "symbols": len(symbols),
                "premium": download_premium_flag,
                "perps": download_perps_flag,
                "premium_file": str(storage_path / premium_file),
                "perps_file": str(storage_path / perps_template.format(frequency="1h")),
            },
            dry_run=True,
        )
        return

    storage_path.mkdir(parents=True, exist_ok=True)
    dictionary_path = write_dictionary(storage_path, symbol_groups)
    summary: dict[str, object] = {"dictionary_file": str(dictionary_path)}
    # 合并数据集中缺失的内容决定退出状态，
    # 与下方按单次请求记录的失败列表不同。
    perps_missing: list[str] = []
    premium_missing: list[str] = []
    perps_failed: list[str] = []
    premium_failed: list[str] = []

    if download_perps_flag:
        perps_output = storage_path / perps_template.format(frequency="1h")
        provider = BinancePublicProvider(market=str(perps_cfg.get("market", "futures")))
        start_date = perps_start
        if args.update and not args.force:
            incremental_start = get_update_start(perps_output, perps_end, 1, symbols, perps_start)
            if incremental_start is None:
                print("\nPerpetual OHLCV already up to date.")
                perps_df = (
                    pl.read_parquet(perps_output) if perps_output.exists() else pl.DataFrame()
                )
                perps_failed = []
            else:
                start_date = incremental_start
                print(f"\nAppending perpetual OHLCV from {start_date}...")
                new_df, perps_failed = download_perps(provider, symbols, start_date, perps_end)
                perps_df = (
                    combine_existing(perps_output, new_df)
                    if not new_df.is_empty()
                    else pl.read_parquet(perps_output)
                )  # 更新分支只在文件已存在时运行
        else:
            print("\nDownloading perpetual OHLCV...")
            new_df, perps_failed = download_perps(provider, symbols, start_date, perps_end)
            if new_df.is_empty():
                # 这不一定是失败：对已完整数据集的重试若全部遭到限流，也会到达此处。
                # 继续检查合并后的数据集，不直接退出，使状态反映磁盘上的实际内容，
                # 且 --allow-partial 仍然适用。提供方返回完全没有列的数据框，
                # 因此既不能合并，也不能排序。
                # --force 表示替换而非合并，因此没有可以回退的数据：
                # 强制刷新却未返回任何数据，就是失败；保留旧行会将过时数据报告为本次结果。
                print(
                    f"No perpetual OHLCV rows returned. {_empty_response_note(perps_output, args.force)}"
                )
                perps_df = (
                    pl.read_parquet(perps_output)
                    if perps_output.exists() and not args.force
                    else new_df
                )
            else:
                perps_df = (
                    combine_existing(perps_output, new_df)
                    if perps_output.exists() and not args.force
                    else new_df.sort(["symbol", "timestamp"])
                )

        if not perps_df.is_empty():
            perps_df = clamp_date_range(perps_df, perps_start, perps_end)
            if not args.symbol:
                perps_df = perps_df.filter(pl.col("symbol").is_in(symbols))
            perps_missing = missing_symbols(perps_df, symbols, perps_failed, updating=args.update)
            atomic_write_parquet(perps_df, perps_output)
            save_partitioned(perps_df, storage_path / "ohlcv_1h")
            profile_path = save_dataset_profile(
                perps_df, perps_output, source="BookCryptoDownloader", timestamp_col="timestamp"
            )
            summary["perps_rows"] = len(perps_df)
            summary["perps_symbols"] = perps_df["symbol"].n_unique()
            summary["perps_missing"] = len(perps_missing)
            summary["perps_output"] = str(perps_output)
            summary["perps_profile"] = str(profile_path)
        else:
            perps_missing = list(symbols)

    if download_premium_flag:
        premium_output = storage_path / premium_file
        provider = BinancePublicProvider(market=str(config.get("market", "futures")))
        start_date = premium_start
        if args.update and not args.force:
            incremental_start = get_update_start(
                premium_output, premium_end, 8, symbols, premium_start
            )
            if incremental_start is None:
                print("\nPremium index already up to date.")
                premium_df = (
                    pl.read_parquet(premium_output) if premium_output.exists() else pl.DataFrame()
                )
                premium_failed = []
            else:
                start_date = incremental_start
                print(f"\nAppending premium index from {start_date}...")
                new_df, premium_failed = download_premium(
                    provider, symbols, start_date, premium_end, premium_interval
                )
                premium_df = (
                    combine_existing(premium_output, new_df)
                    if not new_df.is_empty()
                    else pl.read_parquet(premium_output)
                )
        else:
            print("\nDownloading premium index...")
            new_df, premium_failed = download_premium(
                provider, symbols, start_date, premium_end, premium_interval
            )
            if new_df.is_empty():
                print(
                    f"No premium index rows returned. {_empty_response_note(premium_output, args.force)}"
                )
                premium_df = (
                    pl.read_parquet(premium_output)
                    if premium_output.exists() and not args.force
                    else new_df
                )
            else:
                premium_df = (
                    combine_existing(premium_output, new_df)
                    if premium_output.exists() and not args.force
                    else new_df.sort(["symbol", "timestamp"])
                )

        if not premium_df.is_empty():
            premium_df = clamp_date_range(premium_df, premium_start, premium_end)
            if not args.symbol:
                premium_df = premium_df.filter(pl.col("symbol").is_in(symbols))
            premium_missing = missing_symbols(
                premium_df, symbols, premium_failed, updating=args.update
            )
            atomic_write_parquet(premium_df, premium_output)
            save_partitioned(premium_df, storage_path / "premium_index")
            profile_path = save_dataset_profile(
                premium_df, premium_output, source="BookCryptoDownloader", timestamp_col="timestamp"
            )
            summary["premium_rows"] = len(premium_df)
            summary["premium_symbols"] = premium_df["symbol"].n_unique()
            summary["premium_missing"] = len(premium_missing)
            summary["premium_output"] = str(premium_output)
            summary["premium_profile"] = str(profile_path)
        else:
            premium_missing = list(symbols)

    print_download_summary(summary)

    # 请求的标的在当前磁盘数据中缺失时，以非零状态退出。
    # Binance 会限制这次下载的请求频率：10-15 分钟内约有 700 次调用，
    # 因此返回数据不全是预期会发生的失败。若以 0 退出，download_all.py、CI，
    # 以及只检查状态而不读摘要的读者，就无法区分部分下载与完整下载。
    if perps_missing or premium_missing:
        for label, missing in (
            ("perpetual OHLCV", perps_missing),
            ("premium index", premium_missing),
        ):
            if missing:
                print(f"\n{len(missing)} {label} symbol(s) missing: {', '.join(sorted(missing))}")
        # 重新运行会再次获取所有已配置标的，并将结果合并到磁盘已有数据中，
        # 因此前一次失败的标的可能在第二次运行时获取成功。
        # 这是重试，不是断点续传；--update 才是增量方式，用于延伸窗口，而非填补其中的缺口。
        if args.allow_partial:
            print("\nPartial download accepted (--allow-partial). Re-run to try the rest.")
        else:
            print("\nPartial download. Re-run to try the missing symbols again,")
            print("or pass --allow-partial to accept what arrived.")
            sys.exit(1)


if __name__ == "__main__":
    main()
