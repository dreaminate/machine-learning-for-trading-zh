#!/usr/bin/env python3
"""Download individual CME futures contracts from Databento.

    uv run python data/futures/market/databento_individual.py --estimate
    uv run python data/futures/market/databento_individual.py --product ES
    uv run python data/futures/market/databento_individual.py --definitions

`download.py` fetches *continuous* contracts (`ES.v.0` and friends): one
synthetic series per tenor, already rolled. The roll itself cannot be taught
from those, because the roll is the thing they have already done. So
`02_futures_continuous` reconstructs it from the individual contracts, and this
script is what fetches them.

The request is by parent symbol (`ES.FUT`, `stype_in="parent"`), which returns
every listed contract for the product, outrights and calendar spreads alike.
The spreads are deliberately kept: the notebook filters them out on price, and
seeing that filter matter is part of the lesson. It is why `close` can be
negative in this file.

One file per product, at `futures/market/individual/{PRODUCT}/data.parquet`,
which is where `data/futures/loader.py` looks.

Cost: the default ES and CL windows are a few dollars at daily resolution.
Nothing downloads before the estimate is shown and acknowledged; `--estimate`
prints the estimate and stops.


--definitions 下载代码、到期日、乘数、最小变动及单位，每个单腿合约一行，写入 futures/market/contract_definitions.parquet。Databento 每交易日发布定义，年度快照可覆盖像 ES 和 CL 这类提前一年以上挂牌的合约。ESH6 可表示 2016 或 2026 年 3 月，故以代码和到期日期共同标识。定义下载费用约几美分，先显示估价并确认，--estimate 只估价。
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from ml4t.data.futures.config import DefinitionsConfig

from utils.downloading import (
    databento_acknowledge,
    databento_estimate_only_notice,
    patch_databento_symbology,
    resolve_data_dir,
)

# 各 OHLCV 数据结构对应的 Databento `rtype`，记录在输出中，
# 使读者仅凭文件本身就能判断其时间分辨率。
RTYPE_BY_SCHEMA = {
    "ohlcv-1s": 32,
    "ohlcv-1m": 33,
    "ohlcv-1h": 34,
    "ohlcv-1d": 35,
}


@dataclass
class IndividualConfig:
    """config.yaml 中的 `individual:` 区块。"""

    dataset: str
    schema: str
    stype_in: str
    output_dir: str
    start: str
    end: str
    products: dict[str, dict[str, Any]]

    @classmethod
    def load(cls, config_path: Path) -> IndividualConfig:
        with open(config_path) as f:
            data = yaml.safe_load(f)

        individual = data.get("individual")
        if not individual:
            msg = f"{config_path} has no `individual:` section"
            raise SystemExit(msg)

        return cls(
            dataset=individual.get("dataset", data["dataset"]),
            schema=individual.get("schema", "ohlcv-1d"),
            stype_in=individual.get("stype_in", "parent"),
            output_dir=individual.get("output_dir", "futures/market/individual"),
            start=individual.get("start", data["default_start"]),
            end=individual.get("end", data["default_end"]),
            products=individual.get("products", {}),
        )

    def product_start(self, product: str) -> str:
        return self.products.get(product, {}).get("start", self.start)

    def product_end(self, product: str) -> str:
        return self.products.get(product, {}).get("end", self.end)


def get_config_path() -> Path:
    return Path(__file__).parent / "config.yaml"


def output_path(data_dir: Path, config: IndividualConfig, product: str) -> Path:
    return data_dir / config.output_dir / product / "data.parquet"


def definitions_path(data_dir: Path) -> Path:
    """`06_futures_continuous` 读取合约定义的路径。"""
    return data_dir / "futures" / "market" / "contract_definitions.parquet"


def snapshot_dates(config: IndividualConfig) -> list[str]:
    """从配置窗口起点开始，每年取得一个定义快照。

    使用 ml4t-data 的年内计划日期，缺少计划时取当年第一周。首个快照必须覆盖窗口起点：计划日不晚于起点则使用它，否则从起点请求，除非计划日就在之后一周内。"""
    schedule = {int(d[:4]): d for d in DefinitionsConfig().snapshot_dates}

    def yearly(year: int) -> str:
        return schedule.get(year, f"{year}-01-01")

    start_year, end_year = int(config.start[:4]), int(config.end[:4])
    first = yearly(start_year)
    if first <= config.start or first < _snapshot_window(config.start)[1]:
        days = [first]
    else:
        days = [config.start] + ([first] if first <= config.end else [])
    return days + [
        yearly(y) for y in range(start_year + 1, end_year + 1) if yearly(y) <= config.end
    ]


def parent_symbol(product: str) -> str:
    """Databento 中对应某期货品种全部合约的父级代码。"""
    return f"{product}.FUT"


def estimate_cost(client, config: IndividualConfig, products: list[str]) -> float:
    """对请求的各品种，汇总 Databento 自身给出的费用估算。"""
    total = 0.0
    for product in products:
        try:
            total += client.metadata.get_cost(
                dataset=config.dataset,
                symbols=[parent_symbol(product)],
                schema=config.schema,
                start=config.product_start(product),
                end=config.product_end(product),
                stype_in=config.stype_in,
            )
        except Exception as e:  # noqa: BLE001 - 估算失败不能被理解为费用为 0 美元
            print(f"  WARNING: cost estimate failed for {product}: {e}")
            print("  Treating this product's cost as unknown, not as zero.")
            return float("nan")
    return total


def _snapshot_window(day: str) -> tuple[str, str]:
    """计划中的交易日请求一个时段，其他起点请求一周。

    窗口起点可能是周末或假日，一周范围可覆盖下个交易日；`reduce_definitions` 会把同一合约的多个快照归并为一行。"""
    days = 1 if day in DefinitionsConfig().snapshot_dates else 7
    return day, (date.fromisoformat(day) + timedelta(days=days)).isoformat()


def estimate_definitions_cost(client, config: IndividualConfig, products: list[str]) -> float:
    """汇总各品种各年度定义快照的 Databento 费用估计。"""
    total = 0.0
    for product in products:
        for day in snapshot_dates(config):
            start, end = _snapshot_window(day)
            try:
                total += client.metadata.get_cost(
                    dataset=config.dataset,
                    symbols=[parent_symbol(product)],
                    schema="definition",
                    start=start,
                    end=end,
                    stype_in="parent",
                )
            except Exception as e:  # noqa: BLE001 - a failed estimate must not read as $0
                print(f"  WARNING: cost estimate failed for {product} on {day}: {e}")
                print("  Treating the definitions' cost as unknown, not as zero.")
                return float("nan")
    return total


def reduce_definitions(raw: pl.DataFrame) -> pl.DataFrame:
    """每个单腿合约一行，以代码和到期日期共同为键。

    `raw` 包含多个快照的定义及请求使用的 `product`、`snapshot_date`。剔除 `instrument_class` 为 "S" 的日历价差。同一合约保留最新定义；单位年份代码每十年重复，单独代码不能作主键。"""
    return (
        raw.filter(pl.col("instrument_class") == "F")
        .sort("snapshot_date", descending=True)
        .unique(subset=["product", "symbol", "expiration"], keep="first")
        .select(
            "product",
            "symbol",
            "expiration",
            pl.col("unit_of_measure_qty").cast(pl.Float64).alias("multiplier"),
            pl.col("min_price_increment").cast(pl.Float64).alias("tick_size"),
            pl.col("unit_of_measure").cast(pl.String).alias("unit"),
        )
        .sort("product", "expiration")
    )


def download_definitions(client, config: IndividualConfig, products: list[str]) -> pl.DataFrame:
    """获取并归并每个品种的年度定义快照。"""
    snapshots = []
    for product in products:
        for day in snapshot_dates(config):
            start, end = _snapshot_window(day)
            data = client.timeseries.get_range(
                dataset=config.dataset,
                symbols=[parent_symbol(product)],
                schema="definition",
                start=start,
                end=end,
                stype_in="parent",
            )
            df = pl.from_pandas(data.to_df().reset_index())
            if df.is_empty():
                continue
            snapshots.append(
                df.select(
                    "symbol",
                    "instrument_class",
                    "expiration",
                    "unit_of_measure_qty",
                    "min_price_increment",
                    "unit_of_measure",
                ).with_columns(pl.lit(product).alias("product"), pl.lit(day).alias("snapshot_date"))
            )

    if not snapshots:
        msg = f"Databento returned no definitions for {products}"
        raise SystemExit(msg)
    definitions = reduce_definitions(pl.concat(snapshots))
    empty = set(products) - set(definitions["product"].unique())
    if empty:
        msg = f"No outright contract definitions for {sorted(empty)}"
        raise SystemExit(msg)
    return definitions


def download_product(client, config: IndividualConfig, product: str, path: Path) -> int:
    """获取一个品种的合约并写入 parquet，返回行数。"""
    data = client.timeseries.get_range(
        dataset=config.dataset,
        symbols=[parent_symbol(product)],
        schema=config.schema,
        start=config.product_start(product),
        end=config.product_end(product),
        stype_in=config.stype_in,
    )

    df = pl.from_pandas(data.to_df().reset_index())

    # to_df() 将索引命名为 ts_event；加载函数与 Notebook 预期的是 `timestamp`。
    if "ts_event" in df.columns:
        df = df.rename({"ts_event": "timestamp"})

    # `symbol` 随合约而异，长度也不同；Notebook 按 instrument_id 分组。
    # 保留随书产物的列及其顺序，使重新下载的数据能与学生已有的数据比较。
    keep = [
        "timestamp",
        "rtype",
        "publisher_id",
        "instrument_id",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]
    missing = [c for c in keep if c not in df.columns]
    if missing:
        msg = f"{product}: Databento response is missing {missing}; got {df.columns}"
        raise SystemExit(msg)

    df = df.select(keep).with_columns(pl.lit(product).alias("product"))
    df = df.sort(["timestamp", "instrument_id"])

    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="zstd")
    return df.height


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--product",
        "-p",
        action="append",
        dest="products",
        help="Product(s) to download (can repeat). Default: all in the config",
    )
    parser.add_argument("--start-date", default=None, help="Override start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", default=None, help="Override end date (YYYY-MM-DD)")
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        metavar="USD",
        help="Refuse to download if the estimate exceeds this",
    )
    parser.add_argument(
        "--estimate",
        "--estimate-only",
        "-e",
        action="store_true",
        help="Print the cost estimate and stop",
    )
    parser.add_argument(
        "--dry-run", "-n", action="store_true", help="Show what would be downloaded"
    )
    parser.add_argument(
        "--force", "-f", action="store_true", help="Re-download even if the file exists"
    )
    parser.add_argument(
        "--definitions",
        action="store_true",
        help="Download the contract definitions file instead of the price bars",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to config YAML")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override the data directory")
    args = parser.parse_args()

    config_path = args.config or get_config_path()
    if not config_path.exists():
        print(f"ERROR: config not found: {config_path}")
        return 1

    config = IndividualConfig.load(config_path)
    if args.start_date:
        config.start = args.start_date
    if args.end_date:
        config.end = args.end_date
    if config.start > config.end:
        print(f"ERROR: the window starts after it ends: {config.start} to {config.end}")
        return 1

    products = args.products or list(config.products)
    unknown = [p for p in products if p not in config.products]
    if unknown:
        print(f"ERROR: not in the config's individual products: {unknown}")
        print(f"Available: {list(config.products)}")
        return 1

    data_dir = resolve_data_dir(args.data_dir)

    if args.definitions:
        defs_path = definitions_path(data_dir)
        existing = pl.read_parquet(defs_path) if defs_path.exists() else None
        have = (
            []
            if existing is None or args.force
            else [p for p in products if p in set(existing["product"])]
        )
        for product in have:
            print(f"  {product}: definitions already in {defs_path} (--force to redo)")
        todo = [p for p in products if p not in have]
        if not todo:
            print("\nNothing to do.")
            return 0
        print(f"\nTo download: contract definitions for {', '.join(todo)}")
        print(f"  snapshots on {', '.join(snapshot_dates(config))}")
    else:
        todo, have = [], []
        for product in products:
            path = output_path(data_dir, config, product)
            (have if path.exists() and not args.force else todo).append(product)

        for product in have:
            path = output_path(data_dir, config, product)
            print(f"  {product}: already at {path} (--force to redo)")

        if not todo:
            print("\nNothing to do.")
            return 0

        print(f"\nTo download: {', '.join(todo)}")
        for product in todo:
            print(
                f"  {product}  {parent_symbol(product)}  {config.schema}  "
                f"{config.product_start(product)} to {config.product_end(product)}"
            )

    if args.dry_run:
        print("\n--dry-run: stopping before any request.")
        return 0

    if not os.environ.get("DATABENTO_API_KEY"):
        print("\nERROR: DATABENTO_API_KEY is not set. Put it in .env or the environment.")
        return 1

    try:
        import databento as db

        patch_databento_symbology()
        client = db.Historical()
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: could not initialize the Databento client: {e}")
        return 1

    estimate = estimate_definitions_cost if args.definitions else estimate_cost
    cost = estimate(client, config, todo)
    if cost != cost:  # NaN：至少一项估算失败
        print("\nRefusing to download without a cost estimate.")
        return 1

    if args.estimate:
        databento_estimate_only_notice(cost)
        return 0

    if args.max_cost is not None and cost > args.max_cost:
        print(f"\nEstimated ${cost:.2f} exceeds --max-cost ${args.max_cost:.2f}. Not downloading.")
        print("Raise --max-cost, or narrow it with --product / --start-date / --end-date.")
        return 1

    if not databento_acknowledge(cost, force=args.force):
        print("Cancelled.")
        return 0

    if args.definitions:
        print("\nDownloading contract definitions ...")
        definitions = download_definitions(client, config, todo)
        print(f"  {definitions.height:,} contracts for {', '.join(todo)}")
        if existing is not None:
            # 保留其他品种的定义，只替换本次下载品种的记录。
            kept = existing.filter(~pl.col("product").is_in(todo))
            definitions = pl.concat(
                [kept, definitions.select(kept.columns)], how="vertical_relaxed"
            )
            definitions = definitions.sort("product", "expiration")
        defs_path.parent.mkdir(parents=True, exist_ok=True)
        definitions.write_parquet(defs_path, compression="zstd")
        print(f"  {definitions.height:,} contracts -> {defs_path}")
    else:
        for product in todo:
            path = output_path(data_dir, config, product)
            print(f"\nDownloading {product} ...")
            rows = download_product(client, config, product, path)
            print(f"  {rows:,} rows -> {path}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
