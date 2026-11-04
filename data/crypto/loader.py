"""加密资产加载器：市场数据（OHLCV、溢价指数）与链上数据（DefiLlama TVL、CoinGecko）。"""

from typing import Literal

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH
from utils.data_quality import apply_max_symbols


def list_crypto_perps() -> list[str]:
    """列出本地数据存储中可用的永续期货标的。

    返回：
        已排序的 Binance USDT 永续期货列表，例如
        ``["AAVEUSDT", ..., "XRPUSDT"]``。

    异常：
        DataNotFoundError: 缺少 ``crypto/perps_1h.parquet`` 时抛出。

    示例：
        >>> list_crypto_perps()[:3]
        ['AAVEUSDT', 'ADAUSDT', 'APTUSDT']
    """
    path = ML4T_DATA_PATH / "crypto" / "market" / "perps_1h.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Crypto Perpetuals OHLCV",
            path=path,
            download_script="data/crypto/market/download.py",
            readme="data/crypto/README.md",
        )
    return pl.scan_parquet(path).select("symbol").unique().collect().to_series().sort().to_list()


def load_crypto_premium(
    frequency: Literal["1h", "8h"] = "8h",
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    """加载资金费率套利案例研究所用的加密资产溢价指数。

    参数：
        frequency: 数据频率。"8h" 在每个资金费周期内提供一根 K 线，默认值为 "8h"。
        symbols: 可选的标的筛选列表，例如 ["BTCUSDT", "ETHUSDT"]。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        max_symbols: 最多保留 N 个随机标的；0 表示全部。抽样结果由种子确定。

    返回：
        包含 timestamp、symbol、premium_index_open/high/low/close 列的 DataFrame。
        Binance 以 K 线开始时间标记 `timestamp`，因此标记为 00:00 的 8 小时 K 线
        覆盖 00:00-08:00，其收盘值是进入 08:00 资金费结算时的溢价。
        应将 K 线与其时间戳之后一个周期的结算时点配对。
    """
    filename = f"premium_index_{frequency}.parquet"
    path = ML4T_DATA_PATH / "crypto" / "market" / filename
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Crypto Premium Index",
            path=path,
            download_script="data/crypto/market/download.py --premium",
            readme="data/crypto/README.md",
        )

    df = pl.read_parquet(path)

    # 应用筛选条件
    if symbols:
        df = df.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        df = df.filter(pl.col("timestamp").dt.date() >= pl.lit(start_date).str.to_date())
    if end_date:
        df = df.filter(pl.col("timestamp").dt.date() <= pl.lit(end_date).str.to_date())

    return apply_max_symbols(df, max_symbols)


def load_crypto_perps(
    frequency: Literal["1h", "8h"] = "1h",
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_symbols: int = 0,
) -> pl.DataFrame:
    """加载加密资产永续期货 OHLCV 数据。

    参数：
        frequency: 数据频率。``"1h"`` 返回原始小时频数据；``"8h"`` 返回与
            资金费结算时点对齐的 8 小时 K 线，即 UTC 00:00、08:00、16:00。
        symbols: 可选标的列表，例如 ``["BTCUSDT", "ETHUSDT"]``。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。
        max_symbols: 最多保留 N 个随机标的；0 表示全部。抽样结果由种子确定。

    返回：
        包含 timestamp、symbol、open、high、low、close、volume 的 DataFrame。
    """
    # 始终从 1 小时频源数据加载
    filename = "perps_1h.parquet"
    path = ML4T_DATA_PATH / "crypto" / "market" / filename
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Crypto Perpetuals OHLCV",
            path=path,
            download_script="data/crypto/market/download.py",
            readme="data/crypto/README.md",
        )

    lf = pl.scan_parquet(path)
    ts_type = lf.collect_schema()["timestamp"]
    tz = getattr(ts_type, "time_zone", None)

    def _ts_lit(d: str) -> pl.Expr:
        e = pl.lit(d).str.to_datetime()
        return e.dt.replace_time_zone(tz) if tz else e

    # 重采样前应用筛选，通过行组裁剪下推到 parquet
    if symbols:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    if start_date:
        lf = lf.filter(pl.col("timestamp") >= _ts_lit(start_date))
    if end_date:
        # 日内数据纳入 end_date 当日全部记录
        lf = lf.filter(pl.col("timestamp") < _ts_lit(end_date) + pl.duration(days=1))

    df = lf.collect()
    # 重采样前应用 max_symbols
    df = apply_max_symbols(df, max_symbols)

    if frequency == "8h":
        # 重采样为与资金费结算时点对齐的 8 小时 K 线，即 UTC 00:00、08:00、16:00
        df = (
            df.sort(["symbol", "timestamp"])
            .group_by_dynamic(
                "timestamp",
                every="8h",
                period="8h",
                by="symbol",
                closed="left",
                label="left",
            )
            .agg(
                pl.col("open").first(),
                pl.col("high").max(),
                pl.col("low").min(),
                pl.col("close").last(),
                pl.col("volume").sum(),
            )
            .sort(["symbol", "timestamp"])
        )

        # 连接溢价指数数据。两侧都是以 K 线开始时间标记的 Binance K 线，
        # 因此时间戳可直接对齐。
        premium_path = ML4T_DATA_PATH / "crypto" / "market" / "premium_index_8h.parquet"
        if premium_path.exists():
            premium = pl.read_parquet(premium_path)
            if symbols:
                premium = premium.filter(pl.col("symbol").is_in(df["symbol"].unique()))
            df = df.join(premium, on=["symbol", "timestamp"], how="left")

    return df


# --- 链上数据 / DeFi 指标 ---


def load_defillama_chain_tvl(chain: str = "total") -> pl.DataFrame:
    """从 DefiLlama 加载历史总锁仓价值（TVL）。

    数据由 ``data/crypto/onchain/download.py`` 生成。

    参数：
        chain: ``"total"``（默认）表示全部链的 DeFi TVL 汇总；也可指定
            ``"Ethereum"``、``"Solana"``、``"BSC"``、``"Arbitrum"`` 等链，
            与小写文件名后缀匹配。

    返回：
        包含 Date 类型 ``timestamp`` 与 float 类型 ``tvl_usd`` 的 DataFrame。
    """
    suffix = chain.lower()
    path = ML4T_DATA_PATH / "crypto" / "onchain" / f"defillama_tvl_{suffix}.parquet"
    if not path.exists():
        chains_flag = "" if suffix == "total" else f" --chains {chain}"
        raise DataNotFoundError(
            dataset_name=f"DefiLlama TVL ({chain})",
            path=path,
            download_script=f"data/crypto/onchain/download.py --dataset defillama{chains_flag}",
            readme="data/crypto/onchain/README.md",
        )
    return pl.read_parquet(path)


def load_coingecko_ohlcv(coin: str = "ethereum") -> pl.DataFrame:
    """从 CoinGecko 加载单一币种的日频价格与成交量。

    数据由 ``data/crypto/onchain/download.py --dataset coingecko`` 生成。
    免费版窗口只覆盖 365 天；重新运行下载器即可刷新。

    参数：
        coin: 小写 CoinGecko 币种标识，默认为 ``"ethereum"``。

    返回：
        包含 Date 类型 ``timestamp``、``price_usd``、``volume_usd`` 的 DataFrame。
    """
    path = ML4T_DATA_PATH / "crypto" / "onchain" / f"coingecko_{coin.lower()}.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name=f"CoinGecko OHLCV ({coin})",
            path=path,
            download_script=f"data/crypto/onchain/download.py --dataset coingecko --coins {coin}",
            readme="data/crypto/onchain/README.md",
        )
    return pl.read_parquet(path)
