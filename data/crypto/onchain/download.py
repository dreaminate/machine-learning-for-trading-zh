#!/usr/bin/env python3
"""从 DefiLlama 和 CoinGecko 下载 DeFi 链上指标。

第 4 章的链上分析与 DeFi TVL Notebook 使用两个无需 API 密钥的公开接口：

  - DefiLlama historicalChainTvl        总 TVL 与分链 TVL
  - CoinGecko /coins/{id}/market_chart  日频简化 OHLCV，免费版最多回溯 365 天

脚本将两个数据源统一整理为单一频率的 parquet 文件。notebook 可直接调用
`load_defillama_chain_tvl()` 和 `load_coingecko_ohlcv()`，无需各自编写 HTTP 请求。

`$ML4T_DATA_PATH/crypto/onchain/` 下的输出结构如下：

    defillama_tvl_total.parquet       全链 DeFi 总 TVL
    defillama_tvl_<chain>.parquet     单条链的 TVL，例如 Ethereum、Solana
    coingecko_<coin>.parquet          单个币种的日度价格与成交量

用法：
    # 默认：总 TVL、4 条主要公链的 TVL 与 ETH 价格
    python data/crypto/onchain/download.py

    # 仅下载总 TVL 与分链 TVL，不下载价格
    python data/crypto/onchain/download.py --dataset defillama

    # 仅下载 ETH 价格，免费版回溯窗口为 365 天
    python data/crypto/onchain/download.py --dataset coingecko

    # 自定义公链列表
    python data/crypto/onchain/download.py --chains Ethereum,Solana,Arbitrum

限流说明：DefiLlama 限额宽松，未公开明确的请求上限；CoinGecko 免费版为每分钟 10-50 次请求，
因此脚本会在不同币种之间等待一段时间。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl
import requests

from utils.downloading import resolve_data_dir

DEFILLAMA_TOTAL_URL = "https://api.llama.fi/v2/historicalChainTvl"
DEFILLAMA_CHAIN_URL = "https://api.llama.fi/v2/historicalChainTvl/{chain}"
COINGECKO_MARKET_URL = "https://api.coingecko.com/api/v3/coins/{coin}/market_chart"

DEFAULT_CHAINS = ["Ethereum", "Solana", "BSC", "Arbitrum"]
DEFAULT_COINS = ["ethereum"]  # CoinGecko id，使用小写

REQUEST_TIMEOUT = 60
COINGECKO_SLEEP = 2.0  # 不同币种请求之间的等待秒数，用于遵守免费版限流


def _fetch_defillama_total() -> pl.DataFrame:
    resp = requests.get(DEFILLAMA_TOTAL_URL, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    return (
        pl.DataFrame(
            {
                "timestamp": [d["date"] for d in data],
                "tvl_usd": [d["tvl"] for d in data],
            }
        )
        .with_columns(pl.from_epoch("timestamp", time_unit="s").cast(pl.Date))
        .sort("timestamp")
    )


def _fetch_defillama_chain(chain: str) -> pl.DataFrame:
    resp = requests.get(DEFILLAMA_CHAIN_URL.format(chain=chain), timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    return (
        pl.DataFrame(
            {
                "timestamp": [d["date"] for d in data],
                "tvl_usd": [d["tvl"] for d in data],
            }
        )
        .with_columns(pl.from_epoch("timestamp", time_unit="s").cast(pl.Date))
        .sort("timestamp")
    )


def _fetch_coingecko_ohlcv(coin: str, days: int) -> pl.DataFrame:
    # CoinGecko 的 prices 与 total_volumes 均返回 [[ts_ms, value], ...] 数组；
    # 免费版仅支持日频。
    params = {"vs_currency": "usd", "days": str(days), "interval": "daily"}
    resp = requests.get(
        COINGECKO_MARKET_URL.format(coin=coin), params=params, timeout=REQUEST_TIMEOUT
    )
    resp.raise_for_status()
    data = resp.json()
    return (
        pl.DataFrame(
            {
                "timestamp": [p[0] for p in data["prices"]],
                "price_usd": [p[1] for p in data["prices"]],
                "volume_usd": [v[1] for v in data["total_volumes"]],
            }
        )
        .with_columns(pl.from_epoch("timestamp", time_unit="ms").cast(pl.Date))
        .sort("timestamp")
    )


def run_defillama(output_dir: Path, chains: list[str], skip_total: bool) -> None:
    if not skip_total:
        print("  DefiLlama total TVL…")
        total = _fetch_defillama_total()
        path = output_dir / "defillama_tvl_total.parquet"
        total.write_parquet(path)
        print(
            f"    → {path.name}  ({len(total):,} rows, "
            f"{total['timestamp'].min()} → {total['timestamp'].max()})"
        )
    for chain in chains:
        print(f"  DefiLlama {chain} TVL…")
        try:
            df = _fetch_defillama_chain(chain)
        except requests.HTTPError as e:
            print(f"    skip {chain}: {e}")
            continue
        path = output_dir / f"defillama_tvl_{chain.lower()}.parquet"
        df.write_parquet(path)
        print(f"    → {path.name}  ({len(df):,} rows)")


def run_coingecko(output_dir: Path, coins: list[str], days: int) -> None:
    for i, coin in enumerate(coins):
        if i > 0:
            time.sleep(COINGECKO_SLEEP)
        print(f"  CoinGecko {coin} (days={days})…")
        try:
            df = _fetch_coingecko_ohlcv(coin, days)
        except requests.HTTPError as e:
            print(f"    skip {coin}: {e}")
            continue
        path = output_dir / f"coingecko_{coin}.parquet"
        df.write_parquet(path)
        print(
            f"    → {path.name}  ({len(df):,} rows, "
            f"{df['timestamp'].min()} → {df['timestamp'].max()})"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Download on-chain DeFi metrics")
    parser.add_argument(
        "--dataset",
        choices=["defillama", "coingecko", "both"],
        default="both",
        help="Which feed to pull (default: both)",
    )
    parser.add_argument(
        "--chains",
        type=str,
        default=",".join(DEFAULT_CHAINS),
        help="[defillama] Comma-separated chain names (default: "
        f"{','.join(DEFAULT_CHAINS)}). Use empty string to skip per-chain.",
    )
    parser.add_argument(
        "--skip-total",
        action="store_true",
        help="[defillama] Skip the aggregate (all-chain) TVL series",
    )
    parser.add_argument(
        "--coins",
        type=str,
        default=",".join(DEFAULT_COINS),
        help=f"[coingecko] Comma-separated coin ids (default: {','.join(DEFAULT_COINS)})",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=365,
        help="[coingecko] Lookback window in days (free tier max 365)",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Override output root (default: $ML4T_DATA_PATH)",
    )
    args = parser.parse_args()

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "crypto" / "onchain"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {output_dir}")

    if args.dataset in ("defillama", "both"):
        chains = [c.strip() for c in args.chains.split(",") if c.strip()]
        run_defillama(output_dir, chains, args.skip_total)

    if args.dataset in ("coingecko", "both"):
        coins = [c.strip().lower() for c in args.coins.split(",") if c.strip()]
        run_coingecko(output_dir, coins, args.days)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
