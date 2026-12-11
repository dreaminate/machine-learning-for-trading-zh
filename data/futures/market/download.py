#!/usr/bin/env python3
"""
从 Databento 下载期货数据

由配置驱动、具有幂等性的 CME 连续期货合约下载流程。

功能：
- 从 ``config/cme_futures.yaml`` 读取配置；
- 按品种/年份使用 Hive 分区存储，便于增量更新；
- 自动识别已有数据，避免重复下载；
- 支持追加年份以延长覆盖区间。

用法：
    # 仅估算费用，不下载
    python cme_futures.py --estimate

    # 下载配置中的全部品种，具有幂等性
    python cme_futures.py

    # 下载指定品种
    python cme_futures.py --product ES --product NQ

    # 下载扩展品种，例如加密资产
    python cme_futures.py --extension

    # 试运行，只显示待下载内容
    python cme_futures.py --dry-run

    # 强制重新下载指定年份
    python cme_futures.py --product ES --year 2024 --force

作者：ML4T 第三版
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from utils.downloading import (
    databento_acknowledge,
    databento_estimate_only_notice,
    patch_databento_symbology,
    resolve_data_dir,
)

# ============================================================================
# 配置
# ============================================================================


@dataclass
class FuturesConfig:
    """从 YAML 加载的期货下载配置。"""

    dataset: str
    schema: str
    roll_type: str
    tenors: list[int]
    default_start: str
    default_end: str
    products: dict[str, dict[str, Any]]
    extension_products: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def load(cls, config_path: Path) -> FuturesConfig:
        """从 YAML 文件加载配置。"""
        with open(config_path) as f:
            data = yaml.safe_load(f)

        return cls(
            dataset=data["dataset"],
            schema=data["schema"],
            roll_type=data["roll_type"],
            tenors=data["tenors"],
            default_start=data["default_start"],
            default_end=data["default_end"],
            products=data.get("products", {}),
            extension_products=data.get("extension_products", {}),
        )

    def get_product_start(self, product: str) -> str:
        """返回品种起始日期，优先使用配置，否则使用默认值。"""
        if product in self.products:
            return self.products[product].get("start", self.default_start)
        if product in self.extension_products:
            return self.extension_products[product].get("start", self.default_start)
        return self.default_start

    def get_all_products(self, include_extension: bool = False) -> list[str]:
        """返回待下载品种列表。"""
        products = list(self.products.keys())
        if include_extension:
            products.extend(self.extension_products.keys())
        return products


def get_config_path() -> Path:
    """返回配置文件路径。"""
    return Path(__file__).parent / "config.yaml"


# ============================================================================
# Hive 分区辅助函数
# ============================================================================


def get_hive_base_path(data_dir: Path) -> Path:
    """返回 Hive 分区期货数据的基础路径。"""
    return data_dir / "futures" / "market" / "continuous" / "hourly"


def get_partition_path(data_dir: Path, product: str, year: int) -> Path:
    """返回指定分区路径。"""
    return get_hive_base_path(data_dir) / f"product={product}" / f"year={year}" / "data.parquet"


def get_contract_symbols_path(data_dir: Path) -> Path:
    """连续合约 bar 所用编号到代码表的路径。"""
    return data_dir / "futures" / "market" / "continuous" / "contract_symbols.parquet"


def write_contract_symbols(data_dir: Path, dataset: str) -> int:
    """解析小时 bar 中所有 instrument id 并写入代码映射。

    连续合约按成交量排名，代码提供 bar 实际合约及到期月份。查询不收费，返回成功解析的编号数。"""
    from data.futures.contracts import resolve_contract_symbols

    bars = pl.scan_parquet(
        get_hive_base_path(data_dir) / "product=*" / "year=*" / "data.parquet",
        hive_partitioning=True,
    )
    span = bars.select(
        pl.col("instrument_id").unique().implode().alias("ids"),
        pl.col("timestamp").min().dt.date().alias("start"),
        (pl.col("timestamp").max().dt.date() + timedelta(days=1)).alias("end"),
    ).collect()
    ids = span["ids"][0].to_list()
    symbols = resolve_contract_symbols(ids, span["start"][0], span["end"][0], dataset=dataset)
    path = get_contract_symbols_path(data_dir)
    symbols.write_parquet(path)
    print(f"Contract symbols: {len(ids):,} instrument ids -> {path}")
    return len(ids)


def list_existing_years(data_dir: Path, product: str) -> list[int]:
    """列出指定品种已有数据的年份。"""
    product_dir = get_hive_base_path(data_dir) / f"product={product}"
    if not product_dir.exists():
        return []

    years = []
    for year_dir in product_dir.iterdir():
        if year_dir.is_dir() and year_dir.name.startswith("year="):
            try:
                year = int(year_dir.name.split("=")[1])
                # 检查数据文件是否存在
                if (year_dir / "data.parquet").exists():
                    years.append(year)
            except ValueError:
                continue

    return sorted(years)


def get_year_coverage(
    data_dir: Path, product: str, year: int
) -> tuple[datetime | None, datetime | None, int]:
    """
    返回指定年份分区的日期区间与记录数。

    返回：
        ``(min_date, max_date, row_count)``；分区不存在时返回 ``(None, None, 0)``。
    """
    partition_path = get_partition_path(data_dir, product, year)
    if not partition_path.exists():
        return None, None, 0

    try:
        stats = (
            pl.scan_parquet(partition_path)
            .select(
                pl.col("timestamp").min().alias("min_date"),
                pl.col("timestamp").max().alias("max_date"),
                pl.len().alias("rows"),
            )
            .collect()
        )

        if stats.height == 0:
            return None, None, 0

        return stats["min_date"][0], stats["max_date"][0], stats["rows"][0]
    except Exception:
        return None, None, 0


# ============================================================================
# 覆盖范围分析
# ============================================================================


@dataclass
class YearStatus:
    """单个年份分区的状态。"""

    year: int
    exists: bool
    rows: int
    min_date: datetime | None
    max_date: datetime | None
    complete: bool  # 数据已覆盖至年末；当年则覆盖至 end_date


@dataclass
class ProductCoverage:
    """单个品种的覆盖状态。"""

    product: str
    config_start: str
    config_end: str
    years: dict[int, YearStatus]
    years_to_download: list[int]


def analyze_product_coverage(
    data_dir: Path,
    product: str,
    config: FuturesConfig,
    end_date: str,
) -> ProductCoverage:
    """分析单个品种的数据覆盖范围。"""
    start_date = config.get_product_start(product)
    start_year = int(start_date[:4])
    end_year = int(end_date[:4])

    years = {}
    years_to_download = []

    for year in range(start_year, end_year + 1):
        min_date, max_date, rows = get_year_coverage(data_dir, product, year)

        if rows == 0:
            # 该年份无数据
            years[year] = YearStatus(
                year=year,
                exists=False,
                rows=0,
                min_date=None,
                max_date=None,
                complete=False,
            )
            years_to_download.append(year)
        else:
            # 检查年份是否完整。历史年份若数据结束日在 12 月 31 日前后 5 天内，
            # 即视为完整，以容纳节假日、周末与交易所休市；当前或结束年份相对于
            # end_date 使用相同容差。
            if year == end_year:
                year_end = datetime.strptime(end_date, "%Y-%m-%d")
            else:
                year_end = datetime(year, 12, 31)

            # 完整性判断允许 5 天容差，以处理 12 月 31 日节假日等情况
            complete = (
                max_date is not None and max_date.date() >= (year_end - timedelta(days=5)).date()
            )

            years[year] = YearStatus(
                year=year,
                exists=True,
                rows=rows,
                min_date=min_date,
                max_date=max_date,
                complete=complete,
            )

            if not complete:
                years_to_download.append(year)

    return ProductCoverage(
        product=product,
        config_start=start_date,
        config_end=end_date,
        years=years,
        years_to_download=years_to_download,
    )


# ============================================================================
# 费用估算
# ============================================================================


def estimate_cost(config: FuturesConfig, products: list[str]) -> float | None:
    """估算 `download_full_product` 实际发出请求的费用。

    每个品种调用一次 API，范围从 `get_product_start(product)` 到
    `config.default_end`，与 `download_full_product` 的请求范围完全一致。
    如果改为只估算缺失的*年份*，在某品种仅有部分数据时就会低估账单：
    下载器不接受年份列表，而是一次重新请求该品种的整个区间。
    因此 `--years` 选择的是下载哪些品种，而非每个品种下载多少数据，不能降低价格。

    返回：
        以美元计的估算费用；无法确定时为 None。
        None 表示未知，不是免费，调用方不得将其视为 0。
    """
    try:
        import databento as db

        client = db.Historical()
    except Exception as e:
        print(f"Warning: could not initialize the Databento client: {e}")
        return None

    total_cost = 0.0

    for product in products:
        symbols = [f"{product}.{config.roll_type}.{pos}" for pos in config.tenors]
        start = config.get_product_start(product)
        end = config.default_end

        try:
            total_cost += client.metadata.get_cost(
                dataset=config.dataset,
                symbols=symbols,
                schema=config.schema,
                start=start,
                end=end,
                stype_in="continuous",
            )
        except Exception as e:
            print(f"Warning: cost estimation failed for {product} ({start} to {end}): {e}")
            return None

    return total_cost


# ============================================================================
# 下载函数
# ============================================================================


def download_full_product(
    product: str,
    config: FuturesConfig,
    data_dir: Path,
    dry_run: bool = False,
) -> tuple[int, str]:
    """
    通过一次 API 调用下载单个品种的完整日期区间，再转换为 Hive 分区格式。

    由于减少 API 开销，该方式的效率约为逐年下载的 15 倍。

    返回：
        ``(rows_downloaded, status_message)``。
    """
    import databento as db

    start_date = config.get_product_start(product)
    end_date = config.default_end

    if dry_run:
        return 0, f"[DRY RUN] Would download {product}: {start_date} to {end_date}"

    # 构建连续合约代码
    symbols = [f"{product}.{config.roll_type}.{pos}" for pos in config.tenors]

    try:
        client = db.Historical()
        print(f"    Downloading {product} ({start_date} to {end_date})...", flush=True)

        data = client.timeseries.get_range(
            dataset=config.dataset,
            symbols=symbols,
            schema=config.schema,
            start=start_date,
            end=end_date,
            stype_in="continuous",
        )

        # 修补 databento 0.72.0 的标的编码问题，再通过 parquet 转换
        patch_databento_symbology()
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        data.to_parquet(tmp_path)
        df_pl = pl.read_parquet(tmp_path)
        tmp_path.unlink()

        if df_pl.height == 0:
            return 0, f"No data returned for {product}"

        # Databento 返回 ts_event，将其重命名为标准 timestamp
        if "ts_event" in df_pl.columns:
            df_pl = df_pl.rename({"ts_event": "timestamp"})

        # 解析 symbol 字段；databento 会因调用路径不同使用 asset 或 symbol
        sym_col = (
            "asset" if "asset" in df_pl.columns else "symbol" if "symbol" in df_pl.columns else None
        )

        # 添加不含附加信息的 product 字段，例如 "GF"
        df_pl = df_pl.with_columns(pl.lit(product).alias("product"))

        # 从连续合约 symbol 提取 tenor，例如 GF.v.0 转为 0
        if sym_col:
            df_pl = df_pl.with_columns(
                pl.col(sym_col)
                .str.extract(rf"\.{config.roll_type}\.(\d+)$", 1)
                .cast(pl.Int8)
                .alias("tenor")
            )

        # 选择规范数据结构的输出字段
        keep_cols = [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "rtype",
            "publisher_id",
            "instrument_id",
            "tenor",
            "product",
        ]
        df_pl = df_pl.select([c for c in keep_cols if c in df_pl.columns])

        # 从 timestamp 提取年份，并转换为 Hive 分区格式
        df_pl = df_pl.with_columns(pl.col("timestamp").dt.year().alias("year"))

        total_rows = df_pl.height
        years_written = 0

        # 写入 Hive 分区
        for year in df_pl["year"].unique().sort().to_list():
            year_data = df_pl.filter(pl.col("year") == year)
            output_path = get_partition_path(data_dir, product, year)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # 若已有数据存在，则合并
            if output_path.exists():
                existing = pl.read_parquet(output_path)
                common_cols = [c for c in year_data.columns if c in existing.columns]
                year_data = year_data.select(common_cols)
                existing = existing.select(common_cols)
                combined = pl.concat([existing, year_data])
                combined = combined.unique(subset=["timestamp", "tenor"], keep="last").sort(
                    ["timestamp", "tenor"]
                )
                combined.write_parquet(output_path)
            else:
                year_data.sort(["timestamp", "tenor"]).write_parquet(output_path)

            years_written += 1

        return (
            total_rows,
            f"Downloaded {product}: {total_rows:,} rows -> {years_written} year partitions",
        )

    except Exception as e:
        return 0, f"Error downloading {product}: {e}"


def download_product_efficient(
    product: str,
    config: FuturesConfig,
    data_dir: Path,
    dry_run: bool = False,
) -> dict:
    """
    通过一次 API 调用高效下载单个品种的完整数据。

    返回：
        包含 downloaded、failed、rows、messages 统计的字典。
    """
    rows, msg = download_full_product(product, config, data_dir, dry_run=dry_run)

    stats = {"downloaded": 0, "failed": 0, "rows": 0, "messages": [msg]}

    if rows > 0:
        stats["downloaded"] = 1
        stats["rows"] = rows
    elif "Error" in msg:
        stats["failed"] = 1

    return stats


def download_parallel(
    products_to_download: list[str],
    config: FuturesConfig,
    data_dir: Path,
    workers: int = 4,
    dry_run: bool = False,
) -> dict:
    """
    通过完整区间下载方式并行下载多个品种。

    每个品种通过一次 API 调用下载完整日期区间，再在本地分区；速度约为逐年下载的
    15 倍。

    参数：
        products_to_download: 待下载品种代码列表。
        config: FuturesConfig 实例。
        data_dir: 数据目录路径。
        workers: 并行 worker 数量。
        dry_run: 为 True 时不执行实际下载。

    返回：
        包含聚合统计的字典。
    """
    total_stats = {"downloaded": 0, "failed": 0, "rows": 0, "products_done": 0}
    total_products = len(products_to_download)

    if not products_to_download:
        print("No products to download.")
        return total_stats

    print(f"\nDownloading {total_products} products with {workers} parallel workers...")
    print("(Using efficient full-range downloads - 1 API call per product)")
    print()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        # 使用高效方法提交全部品种下载任务
        futures = {
            executor.submit(download_product_efficient, product, config, data_dir, dry_run): product
            for product in products_to_download
        }

        # 按任务完成顺序处理结果
        for future in as_completed(futures):
            product = futures[future]
            try:
                result = future.result()
                total_stats["downloaded"] += result["downloaded"]
                total_stats["failed"] += result["failed"]
                total_stats["rows"] += result["rows"]
                total_stats["products_done"] += 1

                # 输出进度
                print(
                    f"[{total_stats['products_done']}/{total_products}] {product}: "
                    f"{result['rows']:,} rows"
                )

                # 输出逐项消息
                for msg in result["messages"]:
                    print(f"  {msg}")

            except Exception as e:
                print(f"[ERROR] {product}: {e}")
                total_stats["failed"] += 1
                total_stats["products_done"] += 1

    return total_stats


# ============================================================================
# 主程序
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Download futures data from Databento (config-driven)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Check coverage and estimate cost
    python cme_futures.py --estimate

    # Download all products from config (idempotent)
    python cme_futures.py

    # Download specific products
    python cme_futures.py --product ES --product NQ

    # Download extension products (crypto, etc.)
    python cme_futures.py --extension

    # Dry run (show what would be downloaded)
    python cme_futures.py --dry-run

    # Force re-download specific years
    python cme_futures.py --product ES --year 2024 --force

    # Rewrite only the instrument-id-to-ticker table (no data billed)
    python cme_futures.py --symbology-only
        """,
    )

    # 品种选择
    parser.add_argument(
        "--product",
        "-p",
        action="append",
        dest="products",
        help="Specific product(s) to download (can repeat). Default: all from config",
    )
    parser.add_argument(
        "--extension",
        "-x",
        action="store_true",
        help="Include extension products (crypto, SOFR, etc.)",
    )

    # 年份选择
    parser.add_argument(
        "--year",
        "-y",
        action="append",
        type=int,
        dest="years",
        help="Specific year(s) to download (can repeat). Default: all needed",
    )

    # 日期覆盖
    parser.add_argument(
        "--start-date",
        default=None,
        help="Override the per-product start date from config (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Override end date from config (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        metavar="USD",
        help="Refuse to download if the estimate exceeds this (data/download_all.py passes 125)",
    )

    # 选项
    parser.add_argument(
        "--estimate",
        "--estimate-only",
        "-e",
        action="store_true",
        help="Only estimate costs, don't download",
    )
    parser.add_argument(
        "--dry-run",
        "-n",
        action="store_true",
        help="Show what would be downloaded without downloading",
    )
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Force re-download even if data exists",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config YAML (default: config/cme_futures.yaml)",
    )
    parser.add_argument(
        "--symbology-only",
        action="store_true",
        help="Only (re)write the instrument-id-to-ticker table for the bars on disk (free)",
    )
    parser.add_argument(
        "--parallel",
        "-j",
        type=int,
        default=1,
        metavar="N",
        help="Number of parallel download workers (default: 1 = sequential)",
    )

    args = parser.parse_args()

    # 加载配置
    config_path = args.config or get_config_path()
    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}")
        return 1

    config = FuturesConfig.load(config_path)

    # 获取数据目录
    data_dir = resolve_data_dir(None)

    if args.symbology_only:
        write_contract_symbols(data_dir, config.dataset)
        return 0

    # 确定本次处理的品种。
    if args.products:
        products = args.products
    else:
        products = config.get_all_products(include_extension=args.extension)

    # 覆盖结束日期时会提前 config.default_end 本身，而不只是缩短覆盖分析报告的窗口。
    # `download_full_product` 直接读取 default_end，因此若这里只设置局部 `end_date`，
    # 就只会缩小报告范围，而请求和账单仍覆盖完整区间。
    if args.end_date:
        config.default_end = min(config.default_end, args.end_date)
    end_date = config.default_end

    # 覆盖开始日期时会推迟每个品种的起点，
    # 因此较晚上市的品种不会被回溯到它尚无数据的日期。
    if args.start_date:
        config.default_start = max(config.default_start, args.start_date)
        for table in (config.products, config.extension_products):
            for spec in table.values():
                if "start" in spec:
                    spec["start"] = max(spec["start"], args.start_date)

    print("=" * 70)
    print("DATABENTO FUTURES DOWNLOAD (Config-Driven)")
    print("=" * 70)
    print(f"Config: {config_path}")
    print(f"Data directory: {data_dir}")
    print(f"Dataset: {config.dataset} | Schema: {config.schema}")
    print(f"Roll type: {config.roll_type} | Tenors: {config.tenors}")
    print(
        f"Products: {len(products)} ({', '.join(products[:5])}{'...' if len(products) > 5 else ''})"
    )
    print(f"Date range: (per-product start) to {end_date}")
    print()

    # 分析各品种覆盖范围
    print("=" * 70)
    print("COVERAGE ANALYSIS")
    print("=" * 70)

    coverage_by_product: dict[str, ProductCoverage] = {}
    years_to_download: dict[str, list[int]] = {}

    for product in products:
        cov = analyze_product_coverage(data_dir, product, config, end_date)
        coverage_by_product[product] = cov

        # 按需应用年份筛选
        if args.years:
            years_needed = [y for y in args.years if y in cov.years_to_download or args.force]
        elif args.force:
            # 强制处理区间内全部年份
            start_year = int(config.get_product_start(product)[:4])
            end_year = int(end_date[:4])
            years_needed = list(range(start_year, end_year + 1))
        else:
            years_needed = cov.years_to_download

        years_to_download[product] = years_needed

    # 覆盖范围汇总
    total_years_needed = sum(len(years) for years in years_to_download.values())
    products_needing_update = [p for p, years in years_to_download.items() if years]

    print(f"Products needing updates: {len(products_needing_update)}/{len(products)}")
    print(f"Total year-partitions to download: {total_years_needed}")
    print()

    if products_needing_update:
        print("Products needing data:")
        for product in products_needing_update[:10]:
            years = years_to_download[product]
            cov = coverage_by_product[product]
            existing_years = [y for y, s in cov.years.items() if s.exists]
            print(f"  {product}: need {years} (have: {existing_years or 'none'})")
        if len(products_needing_update) > 10:
            print(f"  ... and {len(products_needing_update) - 10} more")
    else:
        print("All products are up to date!")
        if not args.force:
            print("Use --force to re-download anyway.")
            if not get_contract_symbols_path(data_dir).exists():
                write_contract_symbols(data_dir, config.dataset)
            return 0

    # 费用估算：任何下载前都必须先估算。对实际将请求的品种，
    # 按每次请求覆盖的完整区间估算，使显示金额、确认金额与收费金额一致。
    print()
    print("Estimating download cost...")
    print(f"  full range per product, through {config.default_end} - --years does not narrow it")
    cost = estimate_cost(config, products_needing_update)

    # 费用未知时停止所有付费操作，但 --dry-run 和 --estimate 不会购买数据，
    # 也是错误提示建议使用的选项，因此它们仍可运行，只将费用报告为未知。
    unknown = "unknown (estimate failed)" if cost is None else f"${cost:.2f}"

    if args.estimate:
        if cost is None:
            print(f"\nEstimated cost: {unknown}. Check DATABENTO_API_KEY.")
            return 1
        databento_estimate_only_notice(cost)
        return 0

    if args.dry_run:
        print(f"\n[DRY RUN] Estimated cost: {unknown}")
        print("[DRY RUN] Would download the products listed above.")
        return 0

    if cost is None:
        print("\nCould not establish the cost. Refusing to start a paid download blind.")
        print("Check DATABENTO_API_KEY and re-run; use --dry-run to see what would be requested.")
        return 1

    if args.max_cost is not None and cost > args.max_cost:
        print(f"\nEstimated ${cost:.2f} exceeds --max-cost ${args.max_cost:.2f}. Not downloading.")
        print("Raise --max-cost, or narrow it with --product / --start-date.")
        return 1

    # 付费下载前要求明确确认
    if not databento_acknowledge(cost, force=args.force):
        print("Download cancelled.")
        return 0

    # 下载
    print()
    print("=" * 70)
    print("DOWNLOADING")
    print("=" * 70)

    if args.parallel > 1:
        # 高效并行下载模式，每个品种调用一次 API
        stats = download_parallel(
            products_needing_update,
            config,
            data_dir,
            workers=args.parallel,
            dry_run=args.dry_run,
        )
    else:
        # 高效串行下载模式，每个品种调用一次 API
        stats = {"downloaded": 0, "skipped": 0, "failed": 0, "rows": 0}

        for product in products_needing_update:
            result = download_product_efficient(product, config, data_dir, dry_run=args.dry_run)

            if result["rows"] > 0:
                stats["downloaded"] += 1
                stats["rows"] += result["rows"]
            elif result["failed"] > 0:
                stats["failed"] += 1
            else:
                stats["skipped"] += 1

            for msg in result["messages"]:
                print(f"  {msg}")

    # 汇总
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Products downloaded: {stats['downloaded']}")
    print(f"Total rows: {stats['rows']:,}")
    if "skipped" in stats:
        print(f"Skipped: {stats['skipped']}")
    print(f"Failed: {stats['failed']}")

    if stats["downloaded"]:
        write_contract_symbols(data_dir, config.dataset)

    return 0


if __name__ == "__main__":
    exit(main())
