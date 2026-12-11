"""识别每根 CME 连续合约 bar 对应的挂牌合约及到期月份。

Databento 的 ``ES.v.0``、``ES.v.1`` 等按成交量排名，``tenor`` 不代表到期顺序，换月时第二名可能最早到期。bar 携带 ``instrument_id``，通过代码映射得到 ``ESH4`` 一类交易所代码，再从月份和年份标记确定合约月。编号会跨时期复用，因此必须按包含 bar 日期的映射区间解析。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH

CONTRACT_SYMBOLS_PATH = (
    ML4T_DATA_PATH / "futures" / "market" / "continuous" / "contract_symbols.parquet"
)
MONTH_CODES = {code: month for month, code in enumerate("FGHJKMNQUVXZ", start=1)}
_TICKER = r"([FGHJKMNQUVXZ])(\d{1,2})$"
_RESOLVE_BATCH = 1000


def resolve_contract_symbols(
    instrument_ids: list[int],
    start: str | date,
    end: str | date,
    dataset: str = "GLBX.MDP3",
    client=None,
) -> pl.DataFrame:
    """查询 ``[start, end)`` 内各 instrument id 对应的交易所代码。

    每个编号、代码、日期区间一行，列为 ``instrument_id``、``raw_symbol``、``d0``、``d1``，有效日期满足 ``d0 <= date < d1``。代码映射查询不收费，任何编号无法解析都会报错。"""
    if client is None:
        import databento as db

        client = db.Historical()
    ids = sorted({int(i) for i in instrument_ids})
    rows: list[tuple[int, str, str, str]] = []
    missing: list[str] = []
    for i in range(0, len(ids), _RESOLVE_BATCH):
        response = client.symbology.resolve(
            dataset=dataset,
            symbols=[str(x) for x in ids[i : i + _RESOLVE_BATCH]],
            stype_in="instrument_id",
            stype_out="raw_symbol",
            start_date=str(start),
            end_date=str(end),
        )
        missing.extend(response.get("not_found", []))
        for key, ranges in response["result"].items():
            rows.extend((int(key), r["s"], r["d0"], r["d1"]) for r in ranges)
    if missing:
        raise ValueError(f"{len(missing)} instrument ids did not resolve: {missing[:10]}")
    return (
        pl.DataFrame(rows, schema=["instrument_id", "raw_symbol", "d0", "d1"], orient="row")
        .with_columns(pl.col("instrument_id").cast(pl.UInt32), pl.col("d0", "d1").str.to_date())
        .sort("instrument_id", "d0")
    )


def load_contract_symbols(path: Path = CONTRACT_SYMBOLS_PATH) -> pl.DataFrame:
    """读取 ``data/futures/market/download.py`` 写入的编号到代码的有效日期映射。"""
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="CME contract symbols",
            path=path,
            download_script="data/futures/market/download.py --symbology-only",
            requires_api_key="DATABENTO_API_KEY",
        )
    return pl.read_parquet(path)


def contract_month(raw_symbol: pl.Expr, on: pl.Expr) -> pl.Expr:
    """以 ``on`` 日期为观察时点，返回代码所指合约月的第一天。

    年份只有一位，存在十年歧义。从 ``on`` 的前一年起，取首个尾数匹配的年份，允许十二月到期合约在次年一月仍交易，排除更早年代。"""
    code = raw_symbol.str.extract(_TICKER, 1)
    digits = raw_symbol.str.extract(_TICKER, 2)
    floor = on.dt.year().cast(pl.Int32) - 1
    year = (
        pl.when(digits.str.len_chars() == 2)
        .then(2000 + digits.cast(pl.Int32))
        .otherwise(floor + (digits.cast(pl.Int32) - floor) % 10)
    )
    month = code.replace_strict(MONTH_CODES, return_dtype=pl.Int32)
    return pl.date(year, month, 1)


def attach_contracts(
    bars: pl.DataFrame, symbols: pl.DataFrame, time_col: str = "timestamp"
) -> pl.DataFrame:
    """为带 ``instrument_id`` 的 bar 添加 ``raw_symbol`` 和 ``contract_month``。

    任何编号若没有覆盖其日期的代码区间就报错，避免将无法识别的合约放入曲线。"""
    on = pl.col(time_col).dt.date() if bars.schema[time_col] != pl.Date else pl.col(time_col)
    keyed = bars.with_columns(
        _date=on, _id=pl.col("instrument_id").cast(pl.UInt32), _row=pl.int_range(pl.len())
    )
    ranges = symbols.select(
        pl.col("instrument_id").cast(pl.UInt32).alias("_id"), "raw_symbol", "d0", "d1"
    ).sort("d0")
    matched = (
        keyed.select("_row", "_id", "_date")
        .sort("_date")
        .join_asof(
            ranges,
            left_on="_date",
            right_on="d0",
            by="_id",
            strategy="backward",
            check_sortedness=False,
        )
        .filter(pl.col("_date") < pl.col("d1"))
    )
    if matched.height != keyed.height:
        unmatched = keyed.join(matched.select("_row"), on="_row", how="anti")
        sample = unmatched.select("instrument_id", "_date").unique().head(5).rows()
        raise ValueError(
            f"{unmatched.height} bars have no contract symbol for their date, e.g. {sample}"
        )
    return (
        keyed.join(matched.select("_row", "raw_symbol"), on="_row")
        .sort("_row")
        .with_columns(contract_month=contract_month(pl.col("raw_symbol"), pl.col("_date")))
        .drop("_date", "_id", "_row")
    )


def expiry_ordered_curve(
    bars: pl.DataFrame,
    price_col: str = "raw_close",
    time_col: str = "timestamp",
    entity_col: str = "product",
    points: int = 3,
) -> pl.DataFrame:
    """按品种、日期输出一行，将合约按到期顺序排列。

    ``bars`` 每个品种、日期、合约一行，包含 ``contract_month`` 和价格。返回 ``f0 .. f{points-1}`` 价格及 ``m0 ..`` 合约月。一个合约同日出现在多个成交量排名时只计一次，缺失或非正价格被排除。少于两个有效合约时 ``f1`` 为空。"""
    ranked = (
        bars.filter(pl.col(price_col) > 0)
        .unique([entity_col, time_col, "contract_month"], keep="first", maintain_order=True)
        .sort(entity_col, time_col, "contract_month")
        .with_columns(_k=pl.int_range(pl.len()).over(entity_col, time_col))
        .filter(pl.col("_k") < points)
    )
    return (
        ranked.pivot(on="_k", index=[entity_col, time_col], values=[price_col, "contract_month"])
        .rename(
            {f"{price_col}_{k}": f"f{k}" for k in range(points)}
            | {f"contract_month_{k}": f"m{k}" for k in range(points)},
            strict=False,
        )
        .sort(entity_col, time_col)
    )


def months_between(earlier: pl.Expr, later: pl.Expr) -> pl.Expr:
    """计算从 ``earlier`` 到 ``later`` 相隔的完整合约月数。"""
    return (later.dt.year() * 12 + later.dt.month()).cast(pl.Int32) - (
        earlier.dt.year() * 12 + earlier.dt.month()
    ).cast(pl.Int32)


def annualized_carry(
    near_price: pl.Expr, far_price: pl.Expr, near_month: pl.Expr, far_month: pl.Expr
) -> pl.Expr:
    """近月与远月价格比的对数，按到期间隔年化。

    近月更贵的 backwardation 为正，contango 为负。"""
    return (near_price / far_price).log() * 12 / months_between(near_month, far_month)
