# ML4T 数据基础设施

这是 *Machine Learning for Trading, 3rd Edition* 的统一数据管理入口。

每个数据集都有自己的目录，包含下载脚本、loader、config 和探索 notebook。所有 loader 都以一致 API 返回 Polars DataFrame。

---

## 快速开始

```bash
# 1. 在仓库根目录 .env 文件中设置数据路径
ML4T_DATA_PATH=/path/to/your/data

# 2. 下载免费数据集（不需要 API keys）
uv run python data/download_all.py --free-only

# 3. 在 notebook 中使用
from data import load_etfs
df = load_etfs()
```

---

## 数据集目录

数据按资产类别和数据类型组织。`类型` 列沿用第 2、4 章的分类体系：market（OHLCV、
microstructure、options）、fundamentals（会计数据与监管申报）、positioning（持仓与
内部人活动）、onchain（加密资产原生基本面）以及 cross-asset（factors、macro、
预测市场、新闻和文本数据）。

| 数据集 | 资产类别 | 类型 | 频率 | 标的数量 | 覆盖区间 | 来源 | 访问方式 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ETF Universe | 股票 | market | 日频 | 100 | 2006-2025 | Yahoo Finance | 无需认证 |
| US Equities | 股票 | market | 日频 | 3,199 | 1962-2018 | NASDAQ DL | 免费 Key |
| S&P 500 Bars | 股票 | market | 日频 | 约 638 | 2017-2021 | AlgoSeek | 待发布 |
| S&P 500 Options | 股票 | market | 日频 | 约 500 | 2017-2021 | AlgoSeek | 待发布 |
| NASDAQ-100 Bars | 股票 | market | 分钟频 | 约 100 | 2020-2021 | AlgoSeek | 待发布 |
| TAQ Tick | 股票 | market | tick | 1 | 2020 年 3 月 | AlgoSeek | 待发布 |
| MBO Tick | 股票 | market | tick | 1 | 2024 年 11 月 | Databento | 手动 |
| NASDAQ ITCH | 股票 | market | tick | 全部 | 视文件而定 | NASDAQ FTP | 无需认证 |
| IEX DEEP/TOPS | 股票 | market | tick | 全部 | 视文件而定 | IEX public | 无需认证 |
| SEC XBRL Fundamentals | 股票 | fundamentals | 季频 | 20 | 2022-2024 | SEC EDGAR | 无需认证 |
| SEC 10-K（SP100） | 股票 | fundamentals | 年频 | 约 100 | 2020-2025 | SEC EDGAR | 无需认证 |
| SEC 10-Q MD&A（SP500） | 股票 | fundamentals | 季频 | 约 600 | 2017-2021 | SEC EDGAR | 无需认证 |
| SEC 8-K（SP100） | 股票 | fundamentals | 事件频 | 约 100 | 2024-2025 | SEC EDGAR | 无需认证 |
| 13F Institutional | 股票 | positioning | 季频 | 10 家机构 | 滚动更新 | SEC EDGAR | 无需认证 |
| Form 4 Insider | 股票 | positioning | 事件频 | 视查询而定 | 视查询而定 | SEC EDGAR | 无需认证 |
| Firm Characteristics | 股票 | 打包数据 | 月频 | 匿名标的 | 1967-2016 | GitHub | 无需认证 |
| CME Futures | 期货 | market | 日频/小时频 | 30 | 2011-2025 | Databento | 付费 |
| CFTC Commitment of Traders | 期货 | positioning | 周频 | 25+ | 2020-2025 | CFTC public | 无需认证 |
| Crypto Perps | 加密资产 | market | 1 小时频 | 19 | 2020-2025 | Binance Public | 无需认证 |
| Crypto Premium | 加密资产 | market | 8 小时频 | 19 | 2020-2025 | Binance Public | 无需认证 |
| DefiLlama TVL | 加密资产 | onchain | 日频 | 多条公链 | 视数据源而定 | DefiLlama | 无需认证 |
| CoinGecko OHLCV | 加密资产 | onchain | 日频 | 视查询而定 | 最近 365 天 | CoinGecko | 无需认证 |
| FX Pairs | 外汇 | market | 4 小时频/日频 | 20 | 2011-2025 | OANDA | 免费 Key |
| FF Factors | 跨资产 | factors | 月频 | 5 | 1926 年至今 | Ken French | 无需认证 |
| AQR Factors | 跨资产 | factors | 月频 | 8 | 视因子而定 | AQR | 无需认证 |
| FRED Macro | 跨资产 | macro | 多种频率 | 40 | 2000-2025 | FRED | 免费 Key |
| Kalshi events | 跨资产 | prediction | 日频 | 视查询而定 | 2021-2025 | Kalshi public | 无需认证 |
| Polymarket events | 跨资产 | prediction | 日频 | 视查询而定 | 2020-2025 | Polymarket public | 无需认证 |
| FNSPID news | 跨资产 | news | 日频 | 4,775 | 1999-2023 | HuggingFace | 无需认证 |
| Bloomberg news archive | 跨资产 | news | 日频 | 混合 | 2006-2013 | HuggingFace | 无需认证 |
| Financial Phrasebank | 跨资产 | text | 静态 | - | 不适用 | HuggingFace | 无需认证 |

**访问方式说明。**“无需认证”表示数据随仓库提供，或可由无需认证的脚本获取；“免费 Key”
表示脚本需要免费的 API key；“付费”表示下载调用计费 API，成本估算见对应数据集说明；
“手动”表示需要从托管 URL 或供应商门户下载，再将文件放入 `$ML4T_DATA_PATH`；
“待发布”表示面向读者的精简 AlgoSeek 数据正在准备托管，发布时会补充下载 URL 和说明。

---

## 下载命令

> **下面时间只是粗略估计。** 实际耗时取决于你的带宽、供应商当前 rate limit 和磁盘速度；请把它们当作量级参考，不是保证。

### 免费数据集（无 API Keys）

```bash
# 一次下载全部免费数据集（包含约 1.5 GB firm-characteristics 数据集；
# 如要跳过，添加 --skip-firm-characteristics）
uv run python data/download_all.py --free-only

# 单个数据集（从仓库根目录执行）
uv run python data/etfs/market/download.py                           # ~30s
uv run python data/crypto/market/download.py                         # ~10-15 min（见说明）
uv run python data/factors/ff_download.py                     # ~5s
uv run python data/factors/aqr_download.py                    # ~5s
uv run python data/equities/firm_characteristics/download.py  # ~1.5 GB，最大免费数据集；下载 + 转换（分钟级，取决于带宽）
uv run python data/futures/positioning/cot_download.py                    # ~2-3 min（CFTC CoT）
```

**加密数据下载时间说明**：Binance public API 每次请求最多返回 1,500 行，服务端响应约 1 秒。下载 19 个 symbol 的 5 年小时数据约需 700 次 API 调用。下载会并行执行（5 并发），但总耗时仍约 10-15 分钟。这是 Binance 服务端 rate limit，不是 bug。

### 需要免费 API Key

```bash
# FRED 宏观指标
uv run python data/macro/download.py

# US Equities（NASDAQ Data Link，已冻结，止于 2018）
uv run python data/equities/market/us_equities/download.py

# FX 货币对（OANDA）
uv run python data/fx/market/download.py              # 4-hourly（默认）
uv run python data/fx/market/download.py --daily      # Daily
```

### 付费 API Key（Databento）

```bash
# CME Futures：务必先估算成本
uv run python data/futures/market/download.py --estimate-only
uv run python data/futures/market/download.py
```

### 手动下载（Databento Download Center）

第 3 章 MBO 切片（NVDA，2024 年 11 月 10 个交易日）最适合从 Databento Download Center 做一次性下载；总成本低于 10 美元，文件会保留 30 天。

逐步说明见 `data/equities/market/microstructure/MBO_DOWNLOAD.md`。如果你已有 `DATABENTO_API_KEY`，也可以使用 API 方案（`mbo_download.py`）。

### 更新已有数据

把数据集扩展到默认结束日期之后：

```bash
uv run python data/download_all.py --update
```

---

## 使用 Loader

所有 loader 都可从 `data` 导入，并返回 Polars DataFrame：

```python
from data import (
    load_etfs,
    load_crypto_perps,
    load_crypto_premium,
    load_cme_futures,
    load_cot,
    load_fx_pairs,
    load_macro,
    load_us_equities,
    load_ff_factors,
    load_aqr_factors,
    load_firm_characteristics,
    load_nasdaq100_bars,
    load_sp500_daily_bars,
    load_sp500_options,
    load_sp500_options_eda,
    load_sp500_options_straddles_raw,
    load_sp500_options_surface,
    load_sp500_options_straddles,
    load_nasdaq100_taq,
    load_mbo_data,
    load_nasdaq_itch,
    load_iex_hist,
)

# 所有 loader 都支持过滤
df = load_etfs(symbols=["SPY", "QQQ"], start_date="2020-01-01")

# Futures 使用 'products' 而不是 'symbols'
futures = load_cme_futures(products=["ES", "NQ"], start_date="2020-01-01")

# 测试模式：限制到 N 个随机 symbols（seed-deterministic）
df = load_etfs(max_symbols=15)
```

缺少数据时，loader 会抛出 `DataNotFoundError`，并附带下载说明。

---

## API Key 配置

### 免费 API Key

| 数据提供方 | 环境变量 | 申请地址 |
| --- | --- | --- |
| FRED | `FRED_API_KEY` | https://fred.stlouisfed.org/docs/api/api_key.html |
| NASDAQ Data Link | `QUANDL_API_KEY` | https://data.nasdaq.com/sign-up |
| OANDA | `OANDA_API_KEY` | https://www.oanda.com/ |

### 付费 API Key

| 数据提供方 | 环境变量 | 费用 |
| --- | --- | --- |
| Databento | `DATABENTO_API_KEY` | 125 美元免费额度 |

### 配置

在仓库根目录创建 `.env`：

```bash
ML4T_DATA_PATH=/path/to/your/data

# 免费 API key
FRED_API_KEY=your-fred-key
QUANDL_API_KEY=your-nasdaq-key
OANDA_API_KEY=your-oanda-key

# 付费 API key
DATABENTO_API_KEY=db-your-key
```

---

## 目录结构

每个数据集目录都是自包含的：下载脚本、loader（或来自父 loader 的 re-export）、README（包含 `DataNotFoundError` 指向的完整说明），以及可选 config 和探索 notebook。

数据按 **资产类别 × 数据类型** 组织，与第 2/4 章分类一致。每个资产类别都有用于 OHLCV 风格数据的 `market/`，并可选包含 `fundamentals/`、`positioning/` 或其他类型专用子目录。跨资产数据集（`factors/`、`macro/`、`prediction_markets/`、`alternative/`）位于顶层。

```
data/
├── __init__.py              # 所有 loader 的统一导入点
├── exceptions.py            # DataNotFoundError, DownloadError, MissingDependencyError
├── download_all.py          # 下载编排器
├── README.md                # 本文件
│
├── equities/                # 美国股票
│   ├── market/              # us_equities、sp500（日频 + options）、nasdaq100、microstructure
│   ├── fundamentals/        # 10-K / 10-Q / 8-K filings、XBRL financials
│   ├── positioning/         # 13F institutional holdings、Form 4 insider
│   ├── firm_characteristics/  # Chen-Pelger-Zhu panel（独立打包数据集）
│   └── loader.py            # 所有 equities loaders 位于一个模块
│
├── futures/                 # CME futures
│   ├── market/              # Databento continuous + individual contracts
│   ├── positioning/         # CFTC Commitment of Traders (CoT)
│   └── loader.py
│
├── crypto/                  # Crypto
│   ├── market/              # Binance perps OHLCV + premium index
│   ├── onchain/             # DefiLlama TVL + CoinGecko OHLCV
│   └── loader.py
│
├── fx/market/               # FX pairs（OANDA）
├── etfs/market/             # ETF universe（Yahoo）
│
├── factors/                 # Fama-French、AQR（cross-asset、academic）
├── macro/                   # FRED macro indicators（cross-asset）
├── prediction_markets/      # Kalshi + Polymarket events
│
└── alternative/             # Cross-asset third-party alt data
    ├── news/                # Bloomberg、FNSPID
    └── text/                # Financial Phrasebook sentiment benchmark
```

每个子目录负责自己数据的生命周期；读者打开任何叶子 README，都应能找到下载命令和文件布局，而不必回查顶层文档。

### 股票 Loader（均位于 `equities/loader.py`）

**市场数据（OHLCV、microstructure、options）：**

| Loader | 数据集 | 来源 |
| ------ | ------- | ------ |
| `load_sp500_index()` | S&P 500 指数 OHLCV | 仓库内置 |
| `load_us_equities()` | 3,199 只美国股票（1962-2018） | NASDAQ DL |
| `load_sp500_daily_bars()` | S&P 500 日频 OHLCV | AlgoSeek |
| `load_sp500_options()` | 原始期权链（旧版） | AlgoSeek |
| `load_sp500_options_eda()` | 期权 EDA 切片（8 个标的，2019-2020） | AlgoSeek 精简版 |
| `load_sp500_options_straddles_raw()` | 保留合约生命周期的 ATM 区间原始期权链（2017-2021） | AlgoSeek 精简版 |
| `load_sp500_options_surface()` | 日度 IV 曲面摘要 | 预先生成 |
| `load_sp500_options_straddles()` | 日度 ATM 跨式组合 | 预先生成 |
| `load_nasdaq100_bars()` | NASDAQ-100 bar；默认分钟频，支持重采样、报价与完整微观结构字段 | AlgoSeek |
| `load_nasdaq100_taq()` | TAQ tick 数据（AAPL，2020-03-13 / 2020-03-16） | AlgoSeek 精简版 |
| `load_mbo_data()` | MBO 订单簿数据 | Databento |
| `load_nasdaq_itch()` | NASDAQ ITCH 消息 | NASDAQ FTP |
| `load_iex_hist()` | IEX DEEP/TOPS 数据 | IEX（免费） |

**基本面数据（SEC filings 与 XBRL）：**

| Loader | 数据集 | 来源 |
| ------ | ------- | ------ |
| `load_sp500_10q_mda()` | S&P 500 10-Q MD&A 文本（2017-2021） | SEC EDGAR |
| `load_sec_filings(form_type)` | 10-K / 10-Q / 8-K 汇总文本 | SEC EDGAR |
| `resolve_sec_filings_dir()` | 按 ticker 组织的申报目录（第 22 章 RAG） | SEC EDGAR |
| `load_sec_xbrl_fundamentals()` | XBRL 财务事实（CIK × 季度 × concept） | SEC XBRL Frames |

**Positioning（13F）：**

| Loader | 数据集 | 来源 |
| ------ | ------- | ------ |
| `load_institutional_holdings_13f()` | 13F 持仓（per-cik，10 家精选机构） | SEC EDGAR |
| `load_13f_bulk_holdings(quarter)` | 13F 全标的池（每季度约 300 万行） | SEC bulk |
| `load_13f_stock_features()` | 股票层面特征（持仓广度、集中度） | 派生数据 |
| `load_13f_edges()` | 机构到股票的图边列表 | 派生数据 |

**Firm characteristics（打包数据集）：**

| Loader | 数据集 | 来源 |
| ------ | ------- | ------ |
| `load_firm_characteristics()` | Chen-Pelger-Zhu 面板（约 180 个收益与会计特征） | GitHub |

---

## 存储需求

| 档位 | 数据集 | 大小 |
| ---- | -------- | ---- |
| 最小 | ETF、Crypto、Factors | 约 70 MB |
| 标准 | 增加 Macro、FX | 约 75 MB |
| 含股票 | 增加 US Equities | 约 740 MB |
| 含期货 | 增加 CME Futures | 约 825 MB |
| 完整 | 增加 AlgoSeek 精简包、ITCH、MBO | 约 7 GB |

---

## 规范 Schema

所有 loader 都返回使用一致列名的数据：

- **实体列**：`symbol`；CME futures 例外，使用 `product`；
- **时间列**：`timestamp`；适用于日频、小时频、分钟频和 tick 等全部频率。

Notebook 应始终使用这些规范列名。如果旧数据文件使用 `asset`、`date`、`ticker` 或 `pair` 等 legacy names，loader 会自动标准化。
