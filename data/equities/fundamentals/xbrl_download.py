#!/usr/bin/env python3
"""从 EDGAR 下载 SEC XBRL 基本面数据。

SEC XBRL Frames API 提供指定日历期间内各申报机构所报告 XBRL 概念的横截面快照。
因子工程需要批量基本面数据时，该方式比逐份解析申报 XML 的成本低得多。

本下载器在 CIK/年份网格上获取一组固定的资产负债表、利润表和现金流量表概念，
从 Submissions API 连接申报日期以保证历史时点正确性，并写入一个规范 parquet。
第 4 章 NB 04（`04_sec_xbrl_fundamentals.py`）及任何下游因子 Notebook
都可通过 `load_sec_xbrl_fundamentals()` 加载函数使用。

Frames 返回的每项财务事实，取自报告该时期的*最新*申报文件。
因此，同一行的财务事实经常来自多个文件：资产负债表来自按时提交的原始申报，
利润表来自最多晚一年提交的比较数据。因此，该行必须以最后一项财务事实的申报日期标记，
即其中所有内容均已公开的日期。若使用更早的申报日期，就会把重述后的数值放在较早日期下，造成前视偏差。

`$ML4T_DATA_PATH/equities/fundamentals/xbrl/` 下的输出布局：

    fundamentals.parquet                 连接后的面板，包含全部请求的
                                         概念 × CIK × 季度
    filing_dates/CIK{cik}.parquet        各 CIK 的 accession → filing_date
                                         缓存，避免重新运行时再次
                                         请求 Submissions API

``fundamentals.parquet`` 的数据结构：

    symbol                来自 CIK→symbol 映射的股票代码；通过 --ciks
                          传入且股票代码未知的 CIK 对应空字符串
    cik                   int
    entity_name           SEC 报告的实体名称
    fiscal_quarter_end    date（XBRL 的 "end" 字段）
    announcement_date     date（该行最后一项财务事实的申报日期，
                          见下文）
    accession             str（announcement_date 所对应的申报编号）
    <concept>_lower       每个获取的概念对应一个数值列，
                          例如 `assets`、`revenues`、`netincomeloss`

用法：
    # 默认：20 只美国主要股票，2022-2024 年，11 个标准概念
    python data/equities/fundamentals/xbrl_download.py

    # 扩大或缩小年份范围
    python data/equities/fundamentals/xbrl_download.py --years 2020,2021,2022,2023,2024

    # 限定到单个公司 CIK
    python data/equities/fundamentals/xbrl_download.py --ciks 320193

    # 覆盖概念列表，使用逗号分隔，不使用分号；
    # 时点型或期间型根据下方概念列表自动识别
    python data/equities/fundamentals/xbrl_download.py --concepts Assets,Revenues,NetIncomeLoss

    # 刷新缓存的申报日期（Submissions API）
    python data/equities/fundamentals/xbrl_download.py --force-filing-dates

限流：SEC EDGAR 上限为每秒 10 次请求。本脚本在请求间等待 0.2 秒，
采用保守设置，与其余 SEC 下载器一致。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl
import requests

from utils.downloading import resolve_data_dir

XBRL_FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/{taxonomy}/{concept}/{unit}/{period}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik_padded}.json"
SUBMISSIONS_BASE_URL = "https://data.sec.gov/submissions/"
HEADERS = {"User-Agent": "ML4T Book stefan@ml4trading.io"}

REQUEST_TIMEOUT = 30
RATE_LIMIT_S = 0.2

# 第 4 章 NB 04 使用的 20 家大盘公司默认 CIK 到股票代码映射。--ciks 会覆盖该列表；
# 未知 CIK 原样保留，symbol 为空。
DEFAULT_CIK_TO_TICKER: dict[int, str] = {
    320193: "AAPL",
    789019: "MSFT",
    1652044: "GOOGL",
    1018724: "AMZN",
    1326801: "META",
    1045810: "NVDA",
    1318605: "TSLA",
    19617: "JPM",
    200406: "JNJ",
    1403161: "V",
    732717: "T",
    1800: "ABT",
    2488: "AMD",
    886982: "GS",
    70858: "BAC",
    51143: "IBM",
    34088: "XOM",
    93410: "CVX",
    21344: "KO",
    78003: "PFE",
}

# 时点型概念：资产负债表项目，期间后缀为 "I"
DEFAULT_INSTANT_CONCEPTS: list[str] = [
    "Assets",
    "StockholdersEquity",
    "LongTermDebt",
    "CashAndCashEquivalentsAtCarryingValue",
    "Liabilities",
]

# 期间型概念：利润表与现金流量表项目，不使用后缀
DEFAULT_DURATION_CONCEPTS: list[str] = [
    "Revenues",
    "NetIncomeLoss",
    "OperatingIncomeLoss",
    "GrossProfit",
    "NetCashProvidedByUsedInOperatingActivities",
    "PaymentsToAcquirePropertyPlantAndEquipment",
]

DEFAULT_CONCEPTS: list[str] = DEFAULT_INSTANT_CONCEPTS + DEFAULT_DURATION_CONCEPTS
DEFAULT_YEARS: list[int] = [2022, 2023, 2024]


def _fetch_xbrl_frame(
    taxonomy: str, concept: str, unit: str, period: str, verbose: bool = False
) -> list[dict] | None:
    """获取一个 XBRL frame，即一个概念 × 一个日历期间。"""
    url = XBRL_FRAMES_URL.format(taxonomy=taxonomy, concept=concept, unit=unit, period=period)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as e:
        if verbose:
            print(f"    {concept}/{period}: request error ({e})")
        return None
    if resp.status_code == 404:
        # 并非所有概念每季度都会披露，例如银行的 GrossProfit；404 属于正常信号，
        # 不表示下载失败。
        return []
    if resp.status_code != 200:
        if verbose:
            print(f"    {concept}/{period}: HTTP {resp.status_code}")
        return []
    try:
        return resp.json().get("data", [])
    except ValueError:
        return []


def _get_json(url: str) -> dict | None:
    """通过 GET 获取一份 Submissions JSON 文档；无法读取时返回 None。"""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return None
        return resp.json()
    except (requests.RequestException, ValueError):
        return None


def _fetch_filing_dates(cik: int) -> dict[str, str]:
    """通过 Submissions API 获取一个 CIK 的 accession → filing_date 映射。

    API 将申报机构的历史拆分存放：最新申报位于 `filings.recent`，
    更早记录则分页保存在 `filings.files` 列出的附加文档中。
    大盘公司的申报历史在几年内就会超出 `recent` 的容量，因此只读取它会导致更早的申报编号无法解析；
    下游表现为 `announcement_date` 为空，按时点查询时无提示地丢弃该行。
    2026-10-12 对默认 20 个 CIK、2022-2024 年范围的实测显示：
    网格所需的 312 个申报编号中，有 53 个位于 `recent` 之外；
    读取分页文档后，全部 312 个均可解析。
    """
    data = _get_json(SUBMISSIONS_URL.format(cik_padded=str(cik).zfill(10)))
    if data is None:
        return {}

    filings = data.get("filings", {})
    mapping: dict[str, str] = {}

    recent = filings.get("recent", {})
    mapping.update(
        zip(recent.get("accessionNumber", []), recent.get("filingDate", []), strict=False)
    )

    for page in filings.get("files", []):
        name = page.get("name")
        if not name:
            continue
        time.sleep(RATE_LIMIT_S)
        older = _get_json(f"{SUBMISSIONS_BASE_URL}{name}")
        if older is None:
            continue
        mapping.update(
            zip(older.get("accessionNumber", []), older.get("filingDate", []), strict=False)
        )

    return mapping


def _load_cached_filing_dates(cache_dir: Path, cik: int) -> dict[str, str] | None:
    path = cache_dir / f"CIK{cik}.parquet"
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    return dict(zip(df["accession"].to_list(), df["filing_date"].to_list(), strict=True))


def _save_cached_filing_dates(cache_dir: Path, cik: int, mapping: dict[str, str]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"CIK{cik}.parquet"
    pl.DataFrame(
        {
            "accession": list(mapping.keys()),
            "filing_date": list(mapping.values()),
        }
    ).write_parquet(path)


def _build_fundamentals(
    target_ciks: set[int],
    instant_concepts: list[str],
    duration_concepts: list[str],
    years: list[int],
    verbose: bool = False,
) -> pl.DataFrame:
    """获取全部请求的概念/季度组合，并筛选目标 CIK。

    每个 (cik, period_end) 对应一条记录，包含该期间报告的所有概念，
    以及这些财务事实来源文件的申报编号集合。Frames API 返回的每项财务事实，
    都取自报告该期间的*最新*申报文件，因此同一季度的内容经常来自多个文件：
    资产负债表来自按时提交的原始申报，利润表来自后来提交的比较数据。
    保留完整编号集合，才能让 `_add_filing_dates` 以其中最晚日期标记该行。
    """
    # (cik, period_end) → 记录字典，为每个 (cik, quarter) 累积概念
    records: dict[tuple[int, str], dict] = {}

    periods = [(y, q) for y in years for q in range(1, 5)]
    total = len(periods)

    for i, (year, quarter) in enumerate(periods, 1):
        print(f"  [{i}/{total}] {year}Q{quarter}…", end="", flush=True)
        items = 0

        instant_period = f"CY{year}Q{quarter}I"
        for concept in instant_concepts:
            data = _fetch_xbrl_frame("us-gaap", concept, "USD", instant_period, verbose)
            time.sleep(RATE_LIMIT_S)
            if not data:
                continue
            for r in data:
                cik = r.get("cik")
                if cik not in target_ciks:
                    continue
                key = (cik, r.get("end"))
                rec = records.setdefault(
                    key,
                    {
                        "cik": cik,
                        "entity_name": r.get("entityName"),
                        "period_end": r.get("end"),
                        "accessions": set(),
                    },
                )
                if r.get("accn"):
                    rec["accessions"].add(r["accn"])
                rec[concept.lower()] = r.get("val")
                items += 1

        duration_period = f"CY{year}Q{quarter}"
        for concept in duration_concepts:
            data = _fetch_xbrl_frame("us-gaap", concept, "USD", duration_period, verbose)
            time.sleep(RATE_LIMIT_S)
            if not data:
                continue
            for r in data:
                cik = r.get("cik")
                if cik not in target_ciks:
                    continue
                key = (cik, r.get("end"))
                rec = records.setdefault(
                    key,
                    {
                        "cik": cik,
                        "entity_name": r.get("entityName"),
                        "period_end": r.get("end"),
                        "accessions": set(),
                    },
                )
                if r.get("accn"):
                    rec["accessions"].add(r["accn"])
                rec[concept.lower()] = r.get("val")
                items += 1

        print(f" ({items} items)")

    if not records:
        return pl.DataFrame()

    rows = [{**rec, "accessions": sorted(rec["accessions"])} for rec in records.values()]
    return pl.DataFrame(rows)


def _add_filing_dates(
    df: pl.DataFrame,
    cache_dir: Path,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """将公告日期连接到基本面面板。"""
    if df.is_empty():
        return df

    ciks = df.select("cik").unique().to_series().to_list()
    mapping: dict[str, str] = {}

    print(f"  Filing dates for {len(ciks)} CIK(s):")
    for i, cik in enumerate(ciks, 1):
        cached = None if force_refresh else _load_cached_filing_dates(cache_dir, cik)
        if cached is not None:
            print(f"    [{i}/{len(ciks)}] CIK {cik}: cached ({len(cached)} filings)")
            mapping.update(cached)
            continue

        dates = _fetch_filing_dates(cik)
        time.sleep(RATE_LIMIT_S)
        print(f"    [{i}/{len(ciks)}] CIK {cik}: fetched ({len(dates)} filings)")
        if dates:
            _save_cached_filing_dates(cache_dir, cik, dates)
            mapping.update(dates)

    if not mapping:
        return df.with_columns(
            pl.col("accessions").list.first().alias("accession"),
            pl.lit(None, dtype=pl.String).alias("filing_date"),
        ).drop("accessions")

    map_df = pl.DataFrame(
        {
            "accession": list(mapping.keys()),
            "filing_date": list(mapping.values()),
        }
    )

    # 一行的可知时间是其中最后一项财务事实公开的日期。
    # 若用更早日期标记，就会在数值申报之前将其视为已公开：
    # Frames API 返回重述后的利润表数据，来源是后续提交的比较数据，
    # 而资产负债表仍来自按时提交的原始申报。2026-10-12 对默认 20 个 CIK 的实测显示，
    # 118 项配对财务事实中，有 109 项来自不同于原先用于标记该行日期的申报文件，
    # 且这 109 项的提交时间全部更晚，间隔最长达十二个月。
    # 取最大日期是保守做法，确保任何值都不会早于实际公开时间被使用。
    indexed = df.with_row_index("_row")
    resolved = (
        indexed.select("_row", "accessions")
        .explode("accessions")
        .rename({"accessions": "accession"})
        .join(map_df, on="accession", how="left")
    )

    dated = (
        resolved.filter(pl.col("filing_date").is_not_null())
        .sort(["_row", "filing_date", "accession"])
        .group_by("_row", maintain_order=True)
        .last()
    )

    # 统计该行有多少项财务事实完全无法确定日期。只取已解析项中的最晚日期，
    # 比不为该行确定日期更糟：如果缺失的是比较数据的申报日期，该行就会保留重述值，
    # 却被标记为原始申报日期，造成该函数本应防止的前视偏差。
    # 只要并非所有财务事实都能解析，就无法确定该行的可知时间。
    unresolved = (
        resolved.group_by("_row", maintain_order=True)
        .agg(pl.col("filing_date").null_count().alias("unresolved"))
        .select("_row", "unresolved")
    )

    # 无法确定日期的行仍记录申报编号，以保留溯源信息；
    # 按时点查询会因日期为空而丢弃该行。
    fallback = (
        resolved.sort(["_row", "accession"])
        .group_by("_row", maintain_order=True)
        .first()
        .select("_row", fallback_accession="accession")
    )

    return (
        indexed.drop("accessions")
        .join(dated, on="_row", how="left")
        .join(unresolved, on="_row", how="left")
        .join(fallback, on="_row", how="left")
        .with_columns(
            pl.when(pl.col("unresolved") > 0)
            .then(pl.lit(None, dtype=pl.String))
            .otherwise(pl.col("filing_date"))
            .alias("filing_date"),
            pl.col("accession").fill_null(pl.col("fallback_accession")),
        )
        .drop("_row", "unresolved", "fallback_accession")
    )


def _finalize(df: pl.DataFrame, cik_to_ticker: dict[int, str]) -> pl.DataFrame:
    """统一字段类型与顺序，生成标准 parquet。"""
    if df.is_empty():
        return df

    df = df.with_columns(
        pl.col("cik").cast(pl.Int64).replace_strict(cik_to_ticker, default="").alias("symbol"),
        pl.col("period_end").str.to_date().alias("fiscal_quarter_end"),
    )

    if "filing_date" in df.columns:
        df = df.with_columns(
            pl.col("filing_date").str.to_date(strict=False).alias("announcement_date")
        ).drop("filing_date")
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Date).alias("announcement_date"))

    leading = [
        "symbol",
        "cik",
        "entity_name",
        "fiscal_quarter_end",
        "announcement_date",
        "accession",
    ]
    concept_cols = [c for c in df.columns if c not in leading and c != "period_end"]
    return df.select(leading + sorted(concept_cols)).sort(["symbol", "fiscal_quarter_end"])


def _split_concepts(concepts: list[str]) -> tuple[list[str], list[str]]:
    """将用户提供的概念列表分成时点型（instant）和期间型（duration）两组。

    DEFAULT_INSTANT_CONCEPTS 中的概念属于时点型，其余均为期间型。
    这与随仓库提供的概念在 XBRL 中的实际定义一致。
    若要添加新的时点型概念，可以扩展 DEFAULT_INSTANT_CONCEPTS。
    """
    known_instant = set(DEFAULT_INSTANT_CONCEPTS)
    instant = [c for c in concepts if c in known_instant]
    duration = [c for c in concepts if c not in known_instant]
    return instant, duration


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download SEC XBRL fundamentals (Frames + Submissions APIs)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--concepts",
        type=str,
        default=",".join(DEFAULT_CONCEPTS),
        help=(
            "Comma-separated us-gaap concept names (default: "
            + ", ".join(DEFAULT_CONCEPTS)
            + "). Instant/duration split auto-detected."
        ),
    )
    parser.add_argument(
        "--years",
        type=str,
        default=",".join(str(y) for y in DEFAULT_YEARS),
        help=f"Comma-separated calendar years (default: {','.join(str(y) for y in DEFAULT_YEARS)})",
    )
    parser.add_argument(
        "--ciks",
        type=str,
        default=None,
        help=(
            "Comma-separated CIKs (default: 20 large-cap US equities). "
            "Unknown CIKs pass through with an empty symbol column."
        ),
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Override output root (default: $ML4T_DATA_PATH)",
    )
    parser.add_argument(
        "--force-filing-dates",
        action="store_true",
        help="Refresh the per-CIK filing-date cache instead of reusing it",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    concepts = [c.strip() for c in args.concepts.split(",") if c.strip()]
    if not concepts:
        print("ERROR: --concepts produced an empty list")
        return 1
    instant, duration = _split_concepts(concepts)

    try:
        years = [int(y.strip()) for y in args.years.split(",") if y.strip()]
    except ValueError:
        print("ERROR: --years must be a comma-separated list of integer years")
        return 1

    if args.ciks:
        try:
            target_ciks = {int(c.strip()) for c in args.ciks.split(",") if c.strip()}
        except ValueError:
            print("ERROR: --ciks must be a comma-separated list of integers")
            return 1
    else:
        target_ciks = set(DEFAULT_CIK_TO_TICKER.keys())

    data_path = resolve_data_dir(args.data_path)
    output_dir = data_path / "equities" / "fundamentals" / "xbrl"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "filing_dates"

    print()
    print(f"Output:         {output_dir}")
    print(f"Years:          {years}")
    print(f"CIKs:           {len(target_ciks)}")
    print(f"Instant:        {len(instant)} concepts")
    print(f"Duration:       {len(duration)} concepts")
    print(f"Filing cache:   {cache_dir}")
    print()

    print("Fetching XBRL frames…")
    raw = _build_fundamentals(target_ciks, instant, duration, years, verbose=args.verbose)
    if raw.is_empty():
        print("No records fetched — nothing to write.")
        return 1

    print()
    print("Joining filing dates…")
    with_dates = _add_filing_dates(raw, cache_dir, force_refresh=args.force_filing_dates)

    panel = _finalize(with_dates, DEFAULT_CIK_TO_TICKER)

    out_path = output_dir / "fundamentals.parquet"
    panel.write_parquet(out_path)

    print()
    print(f"  → {out_path.name}")
    print(f"    rows:     {len(panel):,}")
    print(f"    CIKs:     {panel.select('cik').n_unique()}")
    print(f"    quarters: {panel.select('fiscal_quarter_end').n_unique()}")
    if "announcement_date" in panel.columns:
        have_date = panel.filter(pl.col("announcement_date").is_not_null()).height
        print(f"    filed:    {have_date:,} rows with announcement_date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
