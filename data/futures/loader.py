"""CME 期货数据加载器。"""

from typing import Literal

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH
from utils.data_quality import apply_max_symbols


def load_cme_futures(
    products: list[str] | None = None,
    tenors: list[int] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    frequency: str = "daily",
    continuous: bool = True,
    lazy: bool = False,
    max_symbols: int = 0,
) -> pl.DataFrame | pl.LazyFrame:
    """加载 CME 期货数据。

    默认返回按交易时段对齐的**日频** K 线，供第 6-21 章使用。
    设置 ``frequency="hourly"`` 可读取原始 Databento 小时 K 线，仅第 2 章使用。

    数据流程::

        DataBento API → 小时 OHLCV → 按交易时段对齐的日频 OHLCV
        （下载）         frequency="hourly"   frequency="daily"（默认）

    日频数据在第 2 章的 ``05_futures_session_aggregation.py`` 中生成一次，
    随后供所有后续章节使用。

    参数：
        products: 品种代码，例如 ``["ES", "NQ", "GC"]``。
            为 None 时加载全部可用品种。
        tenors: 每个时段的成交量排名，0 表示最活跃合约。期限曲线须按 contract_month 排序，参见 data.futures.contracts.expiry_ordered_curve。
        start_date: 筛选起始日期，格式为 YYYY-MM-DD。
        end_date: 筛选结束日期，格式为 YYYY-MM-DD。
        frequency: ``"daily"``（默认）返回按交易时段对齐的 K 线；
            ``"hourly"`` 返回原始 Databento K 线。
        continuous: 为 True（默认）时加载按成交量换月的连续合约；
            为 False 时加载单个合约数据。仅在 ``frequency="hourly"`` 时适用。
        lazy: 为 True 时返回 LazyFrame，以延迟执行。
            仅在 ``frequency="hourly"`` 时适用。
        max_symbols: 最多保留 N 个随机品种；0 表示全部。抽样结果由种子确定。

    返回：
        包含期货价格的 DataFrame。

        日频列：session_date、product、tenor、adj_open、adj_high、
        adj_low, adj_close, raw_open, raw_high, raw_low, raw_close, cum_ratio,
        instrument_id、raw_symbol、contract_month、volume、bar_count、session_start、session_end。没有单独的
        ``close`` 列：收益率、动量、波动率和标签应使用经过换月连续化调整的 ``adj_close``；
        持有收益、期限结构、展期收益、名义金额和成本应使用反映同期实际交易价格的 ``raw_close``；
        ``adj_close == raw_close * cum_ratio``。

        小时频列：ts_event、product、tenor、open、high、low、
        close、volume。小时 K 线按单个合约记录，没有进行换月调整，
        因此保留原始 OHLC。

    示例：
        >>> # 日频数据为默认选项，多数 notebook 使用该频率
        >>> df = load_cme_futures(products=["ES", "NQ"], tenors=[0])
        >>>
        >>> # 小时频数据供第 2 章按交易时段聚合的 Notebook 使用
        >>> df = load_cme_futures(products=["ES"], frequency="hourly")
    """
    if frequency == "daily":
        return _load_cme_futures_daily(products, tenors, start_date, end_date, max_symbols)
    elif frequency == "hourly":
        return _load_cme_futures_hourly(
            products, tenors, start_date, end_date, continuous, lazy, max_symbols
        )
    else:
        msg = f"frequency must be 'daily' or 'hourly', got {frequency!r}"
        raise ValueError(msg)


def list_cme_products(frequency: str = "hourly") -> list[str]:
    """列出本地数据存储中可用的 CME 品种代码。

    参数：
        frequency: ``"hourly"``（默认）列出 Hive 分区连续小时频存储
            ``futures/continuous/hourly/product={P}/`` 下的品种；
            ``"individual"`` 列出 ``futures/individual/{P}/data.parquet``
            下具有原始单一合约文件的品种。

    返回：
        已排序的品种代码列表，例如 ``["6A", "6B", ..., "ZW"]``。

    异常：
        DataNotFoundError: 相关目录缺失时抛出。

    示例：
        >>> list_cme_products()[:5]
        ['6A', '6B', '6C', '6E', '6J']
    """
    if frequency == "hourly":
        root = ML4T_DATA_PATH / "futures" / "market" / "continuous" / "hourly"
        if not root.exists():
            raise DataNotFoundError(
                dataset_name="CME Futures Hourly (Continuous Contracts)",
                path=root,
                download_script="data/futures/market/download.py",
                requires_api_key="DATABENTO_API_KEY",
            )
        return sorted(
            p.name.split("=", 1)[1]
            for p in root.iterdir()
            if p.is_dir() and p.name.startswith("product=")
        )
    elif frequency == "individual":
        root = ML4T_DATA_PATH / "futures" / "market" / "individual"
        if not root.exists():
            raise DataNotFoundError(
                dataset_name="CME Futures Individual Contracts",
                path=root,
                download_script="data/futures/market/download.py",
                requires_api_key="DATABENTO_API_KEY",
            )
        return sorted(
            p.name for p in root.iterdir() if p.is_dir() and (p / "data.parquet").exists()
        )
    else:
        msg = f"frequency must be 'hourly' or 'individual', got {frequency!r}"
        raise ValueError(msg)


def _load_cme_futures_daily(
    products: list[str] | None,
    tenors: list[int] | None,
    start_date: str | None,
    end_date: str | None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    """加载按交易时段对齐的 CME 日频期货数据，内部函数。"""
    daily_path = (
        ML4T_DATA_PATH / "futures" / "market" / "continuous" / "daily" / "continuous_daily.parquet"
    )

    if not daily_path.exists():
        raise DataNotFoundError(
            dataset_name="CME Futures Daily (Session-Aligned)",
            path=daily_path,
            instructions=(
                "This dataset is generated from hourly futures data.\n"
                "\n"
                "Step 1 — Generate daily bars from hourly data:\n"
                "  python 02_financial_data_universe/05_futures_session_aggregation.py\n"
                "\n"
                "Step 2 — If hourly data is also missing, download it first:\n"
                "  python data/futures/market/download.py --estimate-only\n"
                "  python data/futures/market/download.py\n"
                "  (requires DATABENTO_API_KEY in .env)"
            ),
            readme="data/futures/README.md",
        )

    lf = pl.scan_parquet(daily_path)

    if products:
        lf = lf.filter(pl.col("product").is_in(products))
    if tenors is not None:
        lf = lf.filter(pl.col("tenor").is_in(tenors))
    if start_date:
        lf = lf.filter(pl.col("session_date") >= pl.lit(start_date).str.to_date())
    if end_date:
        lf = lf.filter(pl.col("session_date") <= pl.lit(end_date).str.to_date())

    df = lf.collect()
    df = apply_max_symbols(df, max_symbols, symbol_col="product")

    return df.sort(["product", "tenor", "session_date"])


def _load_cme_futures_hourly(
    products: list[str] | None,
    tenors: list[int] | None,
    start_date: str | None,
    end_date: str | None,
    continuous: bool,
    lazy: bool,
    max_symbols: int = 0,
) -> pl.DataFrame | pl.LazyFrame:
    """从 Hive 分区存储加载 CME 小时频期货数据，内部函数。"""
    if continuous:
        hive_path = ML4T_DATA_PATH / "futures" / "market" / "continuous" / "hourly"
        if not hive_path.exists():
            raise DataNotFoundError(
                dataset_name="CME Futures Hourly (Continuous Contracts)",
                path=hive_path,
                download_script="data/futures/market/download.py",
                requires_api_key="DATABENTO_API_KEY",
            )

        scan_opts = {
            "hive_partitioning": True,
            "missing_columns": "insert",
            "extra_columns": "ignore",
        }

        if products:
            product_dirs = [
                hive_path / f"product={p}"
                for p in products
                if (hive_path / f"product={p}").exists()
            ]
            if not product_dirs:
                raise DataNotFoundError(
                    dataset_name=f"CME Futures ({', '.join(products)})",
                    path=hive_path,
                    download_script="data/futures/market/download.py",
                    requires_api_key="DATABENTO_API_KEY",
                )
            lf = pl.concat(
                [pl.scan_parquet(str(d / "year=*/data.parquet"), **scan_opts) for d in product_dirs]
            )
        else:
            lf = pl.scan_parquet(str(hive_path / "product=*/year=*/data.parquet"), **scan_opts)

        schema_names = lf.collect_schema().names()
        if "asset" in schema_names and "symbol" not in schema_names:
            lf = lf.with_columns(pl.col("asset").alias("symbol"))
        # 统一时间字段：确保内部筛选使用的 ts_event 与规范数据结构的 timestamp 同时存在
        if "timestamp" in schema_names and "ts_event" not in schema_names:
            lf = lf.with_columns(pl.col("timestamp").alias("ts_event"))
        elif "ts_event" in schema_names and "timestamp" not in schema_names:
            lf = lf.with_columns(pl.col("ts_event").alias("timestamp"))

        if tenors is not None:
            lf = lf.filter(pl.col("tenor").is_in(tenors))

        if start_date:
            lf = lf.filter(
                pl.col("ts_event").dt.date() >= pl.lit(start_date).str.to_date("%Y-%m-%d")
            )

        if end_date:
            lf = lf.filter(pl.col("ts_event").dt.date() <= pl.lit(end_date).str.to_date("%Y-%m-%d"))

        if max_symbols > 0:
            lf = apply_max_symbols(lf, max_symbols, symbol_col="product")

        if lazy:
            return lf
        return lf.collect()

    else:
        individual_dir = ML4T_DATA_PATH / "futures" / "market" / "individual"
        if not individual_dir.exists():
            raise DataNotFoundError(
                dataset_name="CME Futures Individual Contracts",
                path=individual_dir,
                download_script="data/futures/market/download.py",
                requires_api_key="DATABENTO_API_KEY",
            )

        if products is None:
            products = [
                p.name
                for p in individual_dir.iterdir()
                if p.is_dir() and (p / "data.parquet").exists()
            ]

        if not products:
            raise DataNotFoundError(
                dataset_name="CME Futures Individual Contracts",
                path=individual_dir,
                download_script="data/futures/market/download.py",
                requires_api_key="DATABENTO_API_KEY",
            )

        dfs = []
        missing = []
        for product in products:
            path = individual_dir / product / "data.parquet"
            if path.exists():
                df = pl.read_parquet(path)
                if "product" not in df.columns:
                    df = df.with_columns(pl.lit(product).alias("product"))
                dfs.append(df)
            else:
                missing.append(product)

        if missing:
            raise DataNotFoundError(
                dataset_name=f"CME Futures Individual Contracts ({', '.join(missing)})",
                path=individual_dir / missing[0] / "data.parquet",
                download_script="data/futures/market/download.py",
                requires_api_key="DATABENTO_API_KEY",
            )

        result = pl.concat(dfs).sort(["timestamp", "product"])

        if start_date:
            start_dt = pl.lit(start_date).str.to_datetime("%Y-%m-%d")
            result = result.filter(pl.col("timestamp") >= start_dt)
        if end_date:
            end_dt = pl.lit(end_date).str.to_datetime("%Y-%m-%d")
            result = result.filter(pl.col("timestamp") <= end_dt)

        return apply_max_symbols(result, max_symbols, symbol_col="product")


def load_cot(
    products: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """加载 CFTC 交易者持仓报告（Commitment of Traders，COT）数据。

    从 ``$ML4T_DATA_PATH/futures/positioning/cot/{PRODUCT}.parquet`` 读取
    ``data/futures/positioning/cot_download.py`` 生成的逐品种 parquet，并通过
    ``diagonal_relaxed`` 合并为单一 DataFrame，以兼容金融期货 TFF 报告与商品期货
    分类持仓报告（disaggregated）之间的数据结构差异。

    参数：
        products: 品种代码，例如 ``["ES", "NQ", "CL"]``；None 表示加载
            ``futures/positioning/cot/`` 下全部可用品种。
        start_date: 筛选 ``report_date >=`` 该日期，格式为 YYYY-MM-DD。
        end_date: 筛选 ``report_date <=`` 该日期，格式为 YYYY-MM-DD。

    返回：
        DataFrame 包含 ``product``、``report_type``、``report_date``、
        ``open_interest``，以及由报告类型决定的交易者 long/short/net 字段。
        金融期货记录包含 ``dealer_*``、``asset_mgr_*``、``lev_money_*``；
        商品期货记录包含 ``commercial_*``、``managed_money_*``、``swap_*``。

    异常：
        DataNotFoundError: COT 目录缺失或请求品种不存在时抛出。

    示例：
        >>> df = load_cot(products=["ES", "NQ"])
    """
    root = ML4T_DATA_PATH / "futures" / "positioning" / "cot"
    if not root.exists():
        raise DataNotFoundError(
            dataset_name="CFTC Commitment of Traders",
            path=root,
            download_script="data/futures/positioning/cot_download.py",
        )

    available = sorted(p.stem for p in root.glob("*.parquet"))
    if not available:
        raise DataNotFoundError(
            dataset_name="CFTC Commitment of Traders",
            path=root,
            download_script="data/futures/positioning/cot_download.py",
        )

    if products is None:
        products = available
    else:
        missing = [p for p in products if p not in available]
        if missing:
            raise DataNotFoundError(
                dataset_name=f"CFTC COT ({', '.join(missing)})",
                path=root / f"{missing[0]}.parquet",
                download_script="data/futures/positioning/cot_download.py",
            )

    dfs = [pl.read_parquet(root / f"{p}.parquet") for p in products]
    df = pl.concat(dfs, how="diagonal_relaxed")

    if start_date:
        df = df.filter(pl.col("report_date") >= pl.lit(start_date).str.to_date())
    if end_date:
        df = df.filter(pl.col("report_date") <= pl.lit(end_date).str.to_date())

    return df.sort(["product", "report_date"])


def list_cot_products() -> list[str]:
    """列出本地数据存储中可用的 COT 品种代码。

    返回：
        ``$ML4T_DATA_PATH/futures/positioning/cot/`` 下具有逐品种 parquet 的
        已排序品种代码列表。

    异常：
        DataNotFoundError: COT 目录缺失时抛出。
    """
    root = ML4T_DATA_PATH / "futures" / "positioning" / "cot"
    if not root.exists():
        raise DataNotFoundError(
            dataset_name="CFTC Commitment of Traders",
            path=root,
            download_script="data/futures/positioning/cot_download.py",
        )
    return sorted(p.stem for p in root.glob("*.parquet"))
