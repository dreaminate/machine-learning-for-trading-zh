<a id="equity-data"></a>

# 股票数据

股票数据按 **类型** 组织：市场数据（OHLCV、期权、微观结构）、
基本面数据（SEC 申报文件与 XBRL）、持仓数据（13F 与 Form 4）以及独立打包的
公司特征数据集。

<a id="directory"></a>

## 目录

```
equities/
├── loader.py                # 全部股票数据加载函数
├── README.md                # 本文件
│
├── market/                  # 市场数据（OHLCV、期权、微观结构）
│   ├── us_equities/           # NASDAQ Data Link Wiki Prices（1962-2018）
│   ├── sp500/                 # AlgoSeek 日频 K 线与期权切片
│   ├── nasdaq100/             # AlgoSeek 分钟 K 线
│   ├── microstructure/        # TAQ / MBO / ITCH / IEX 逐笔数据
│   ├── sp500.csv              # 指数参考文件
│   └── us_equities_profile.json
│
├── fundamentals/            # SEC 监管申报（文本与 XBRL）
│   ├── 10k/sp100/             # 按股票代码保存的 10-K 文本（S&P 100）
│   ├── 10q/sp500/mda.parquet  # 10-Q MD&A 汇总数据（S&P 500）
│   ├── 8k/sp100/              # 8-K 事件申报（S&P 100）
│   ├── xbrl/                  # XBRL 财务事实（CIK × 季度 × 概念）
│   ├── filings_download.py    # 统一的 10-K / 10-Q / 8-K 下载脚本
│   ├── xbrl_download.py
│   └── README.md
│
├── positioning/             # SEC 监管申报（机构持仓与内部人活动）
│   ├── 13f/                   # 13F 机构持仓（按 CIK 获取与批量获取）
│   ├── form4/                 # Form 4 内部人交易（原始 XML）
│   ├── 13f_download.py
│   ├── form4_download.py
│   └── README.md
│
└── firm_characteristics/    # 独立打包数据集（Chen-Pelger-Zhu）
    ├── firm_characteristics_all.parquet
    ├── download.py
    └── README.md
```

<a id="loaders-all-in-equitiesloaderpy"></a>

## 加载函数（全部在 `equities/loader.py`）

<a id="market"></a>

### 市场数据

| 加载函数 | 数据集 |
| --- | --- |
| `load_sp500_index()` | S&P 500 指数 OHLCV（仓库内置） |
| `load_us_equities()` | 3,199 只美国股票（1962-2018，冻结版）- NASDAQ DL |
| `load_sp500_daily_bars()` | S&P 500 日频 OHLCV - AlgoSeek |
| `load_sp500_options()` | 原始期权链（旧版）- AlgoSeek |
| `load_sp500_options_eda()` | 期权 EDA 切片（8 个标的，2019-2020）- AlgoSeek 精简版 |
| `load_sp500_options_straddles_raw()` | 保留合约生命周期的 ATM 区间原始期权链（2017-2021） |
| `load_sp500_options_surface()` | 日度 IV 曲面摘要 |
| `load_sp500_options_straddles()` | 日度 ATM 跨式组合 |
| `load_nasdaq100_bars()` | NASDAQ-100 分钟 K 线，支持重采样、报价和微观结构字段 |
| `load_nasdaq100_taq()` | TAQ 逐笔数据（AAPL，2020-03-13 / 2020-03-16） |
| `load_mbo_data()` | MBO 订单簿数据 - Databento |
| `load_nasdaq_itch()` | NASDAQ ITCH 消息 |
| `load_iex_hist()` | IEX DEEP/TOPS 数据（免费） |

<a id="fundamentals"></a>

### 基本面数据

| 加载函数 | 数据集 |
| --- | --- |
| `load_sp500_10q_mda()` | S&P 500 10-Q MD&A 文本（2017-2021） |
| `load_sec_filings(form_type, universe)` | 10-K / 10-Q / 8-K 汇总文本 |
| `resolve_sec_filings_dir()` | 按股票代码组织的申报目录（第 22 章 RAG） |
| `load_sec_xbrl_fundamentals()` | XBRL 财务事实（CIK × 季度 × 概念） |

<a id="positioning"></a>

### 持仓数据

| 加载函数 | 数据集 |
| --- | --- |
| `load_institutional_holdings_13f()` | 13F 持仓（按 CIK 获取，10 家精选机构） |
| `load_13f_bulk_holdings(quarter)` | 13F 全标的池（每季度约 300 万行） |
| `load_13f_stock_features()` | 股票层面特征（持仓广度、集中度、持仓市值） |
| `load_13f_edges()` | 机构到股票的图边列表 |

<a id="firm-characteristics"></a>

### 公司特征

| 加载函数 | 数据集 |
| --- | --- |
| `load_firm_characteristics()` | Chen-Pelger-Zhu 面板（约 180 个收益与会计特征） |

<a id="quick-start"></a>

## 快速开始

```bash
# 市场数据
uv run python data/equities/market/us_equities/download.py

# 基本面数据
uv run python data/equities/fundamentals/filings_download.py --form 10-Q --universe sp500
uv run python data/equities/fundamentals/xbrl_download.py

# 持仓数据
uv run python data/equities/positioning/13f_download.py
uv run python data/equities/positioning/form4_download.py --ticker TSLA --count 20

# 公司特征
uv run python data/equities/firm_characteristics/download.py
```

<a id="book-usage"></a>

## 书中使用位置

- **第 2 章**：`02_financial_data_universe/*_eda.py` 使用各类市场数据。
- **第 3 章**：市场微观结构数据（TAQ / MBO / ITCH / IEX）。
- **第 4 章**：基本面数据（XBRL、SEC 申报文件）与持仓数据（13F、Form 4）。
- **第 8 章**：基本面与宏观横截面特征。
- **第 10 章**：10-Q MD&A 申报文本信号与 13F 资产嵌入。
- **第 11-14 章**：公司特征数据作为机器学习资产定价的标准基准。
- **第 16-20 章**：NASDAQ-100 与 S&P 500 期权案例研究。
- **第 22-23 章**：基于 SP100 10-K 的 RAG 与机构持仓关系图。

各类型目录下的子 README 记录许可、磁盘占用、下载命令和文件布局。
