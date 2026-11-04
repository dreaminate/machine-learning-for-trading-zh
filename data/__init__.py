"""ML4T 第三版的数据加载工具。

本包为全书使用的所有数据集提供标准加载函数。

用法：
    from data import load_etfs
    etf_data = load_etfs()

可用加载函数：

参考数据：
- load_sp500_index：S&P 500 指数 OHLCV，1980 年至今。

下载后使用的数据（需要配置 ML4T_DATA_PATH）：
- load_etfs：100 只 ETF 的跨资产案例；
- load_crypto_premium：加密资产资金费率溢价指数；
- load_crypto_perps：加密资产永续期货小时频 OHLCV；
- load_macro：FRED 宏观经济指标；
- load_us_equities：NASDAQ Data Link 美国股票数据，1962-2018；
- load_ff_factors：Fama-French 因子；
- load_aqr_factors：AQR 研究因子；
- load_cme_futures：CME 期货，默认 ``frequency="daily"``，也支持 ``"hourly"``；
- load_cot：各品种 CFTC 交易者持仓报告中的周度持仓；
- load_fx_pairs：OANDA 与 Yahoo 提供的外汇货币对；
- load_firm_characteristics：Chen-Pelger-Zhu 机器学习资产定价公司特征；
- load_nasdaq100_bars：AlgoSeek NASDAQ-100 K 线，默认分钟频，支持任意频率、
  可选报价或完整微观结构字段；
- load_sp500_daily_bars：AlgoSeek S&P 500 日频 OHLCV；
- load_sp500_options_eda：第 2/8 章示例使用的 AlgoSeek 期权链，覆盖 8 个标的、
  2019-2020 年并采用完整数据结构；
- load_sp500_options_straddles_raw：sp500_options 案例的 ATM 区间原始期权链，
  覆盖 2017-2021 年并保留合约生命周期；
- load_sp500_options_surface：派生的日频 IV 曲面汇总；
- load_sp500_options_straddles：派生的日频 30D ATM 跨式组合；
- load_nasdaq100_taq：2020 年 3 月 AlgoSeek TAQ 逐笔数据；
- load_mbo_data：DataBento MBO 逐笔数据，覆盖 NVDA 2024 年 11 月 10 个交易日；
- load_nasdaq_itch：已解析的 NASDAQ ITCH 消息；
- load_fnspid：HuggingFace FNSPID 金融新闻数据集；
- load_financial_phrasebank：Financial Phrasebank 情绪数据集；
- load_sec_filings：采用标准数据结构的 SEC 10-K/10-Q/8-K 申报文件；
- iter_sec_filings：逐条遍历 SEC 申报文件的生成器，替代 resolve_sec_filings_dir；
- load_sp500_10q_mda：``load_sec_filings("10-Q", "sp500")`` 的便捷封装；
- load_sec_xbrl_fundamentals：由 Frames 与 Submissions API 构成的 SEC XBRL 基本面面板；
- load_institutional_holdings_13f：按 CIK 获取的 13F 机构持仓；
- load_13f_bulk_holdings：按季度批量获取的全标的池 13F 机构持仓；
- load_defillama_chain_tvl：DefiLlama DeFi 总锁仓价值；
- load_coingecko_ohlcv：CoinGecko 单一币种日频价格与成交量；
- load_13f_stock_features：由 13F 数据派生的股票层面特征；
- load_13f_edges：用于构图的机构-股票边列表；
- load_kalshi：CFTC 监管、免费获取的 Kalshi 预测市场 OHLCV；
- load_polymarket：免费获取的加密预测市场 Polymarket OHLCV。


异常：
    DataNotFoundError: 所需数据缺失时抛出。
    DownloadError: 下载失败时抛出。
    MissingDependencyError: 未安装必需依赖时抛出。
"""

# 另类数据：跨资产第三方新闻与文本语料
from data.alternative.loader import (
    load_bloomberg_news,
    load_financial_phrasebank,
    load_fnspid,
)

# 加密资产：市场数据与链上数据
from data.crypto.loader import (
    list_crypto_perps,
    load_coingecko_ohlcv,
    load_crypto_perps,
    load_crypto_premium,
    load_defillama_chain_tvl,
)

# 股票：市场、基本面、持仓与公司特征
from data.equities.loader import (
    iter_sec_filings,
    load_13f_bulk_holdings,
    load_13f_edges,
    load_13f_stock_features,
    load_firm_characteristics,
    load_iex_hist,
    load_institutional_holdings_13f,
    load_mbo_data,
    load_nasdaq100_bars,
    load_nasdaq100_taq,
    load_nasdaq_itch,
    load_sec_filings,
    load_sec_xbrl_fundamentals,
    load_sp500_10q_mda,
    load_sp500_daily_bars,
    load_sp500_index,
    load_sp500_options,
    load_sp500_options_eda,
    load_sp500_options_straddles,
    load_sp500_options_straddles_raw,
    load_sp500_options_surface,
    load_us_equities,
)

# ETFs
from data.etfs.loader import list_etfs, load_etfs, load_etfs_unadjusted

# 异常
from data.exceptions import (
    DataNotFoundError,
    DownloadError,
    MissingDependencyError,
)

# 因子
from data.factors.loader import load_aqr_factors, load_ff_factors

# 期货
from data.futures.loader import list_cme_products, list_cot_products, load_cme_futures, load_cot

# FX
from data.fx.loader import list_fx_pairs, load_fx_pairs

# 宏观
from data.macro.loader import load_macro, load_macro_initial_release, load_macro_metadata

# 预测市场
from data.prediction_markets.loader import load_kalshi, load_polymarket

__all__ = [
    # 参考数据
    "load_sp500_index",
    # ETF
    "list_etfs",
    "load_etfs",
    "load_etfs_unadjusted",
    # 加密资产
    "list_crypto_perps",
    "load_crypto_premium",
    "load_crypto_perps",
    # 宏观
    "load_macro",
    "load_macro_initial_release",
    "load_macro_metadata",
    # 股票
    "load_us_equities",
    "load_sp500_daily_bars",
    "load_sp500_options",
    "load_sp500_options_eda",
    "load_sp500_options_straddles_raw",
    "load_sp500_options_surface",
    "load_sp500_options_straddles",
    "load_firm_characteristics",
    # 市场微观结构
    "load_nasdaq100_bars",
    "load_nasdaq100_taq",
    "load_mbo_data",
    "load_nasdaq_itch",
    "load_iex_hist",
    # 因子
    "load_ff_factors",
    "load_aqr_factors",
    # 期货
    "list_cme_products",
    "load_cme_futures",
    "list_cot_products",
    "load_cot",
    # FX
    "list_fx_pairs",
    "load_fx_pairs",
    # 另类数据 / NLP
    "load_institutional_holdings_13f",
    "load_13f_bulk_holdings",
    "load_13f_stock_features",
    "load_13f_edges",
    "load_fnspid",
    "load_bloomberg_news",
    "load_sec_filings",
    "iter_sec_filings",
    "load_sec_xbrl_fundamentals",
    "load_sp500_10q_mda",
    "load_financial_phrasebank",
    "load_defillama_chain_tvl",
    "load_coingecko_ohlcv",
    # 预测市场
    "load_kalshi",
    "load_polymarket",
    # 异常
    "DataNotFoundError",
    "DownloadError",
    "MissingDependencyError",
]
