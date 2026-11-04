<a id="ml4t-data-infrastructure"></a>

# ML4T 数据基础设施

*Machine Learning for Trading, 3rd Edition* 的集中式数据管理。

每个数据集都有独立目录，包含下载脚本、加载器、配置和探索 Notebook。所有加载器通过一致的 API 返回 Polars DataFrame。

---

<a id="quick-start"></a>

## 快速开始

```bash
# 1. 在仓库根目录的 .env 文件中设置数据路径
ML4T_DATA_PATH=/path/to/your/data

# 2. 下载免费数据集（无需 API 密钥）
uv run python data/download_all.py --free-only

# 3. 在 Notebook 中使用
from data import load_etfs
df = load_etfs()
```

---

<a id="dataset-catalog"></a>

## 数据集目录

按资产类别和数据类型组织。“类型”列表示各数据集在第 2／4 章分类体系中的位置：市场数据（OHLCV／微观结构／期权）、基本面数据（会计数据与监管申报）、持仓数据（头寸／内部人活动）、链上数据（加密资产原生基本面），或跨资产数据（因子、宏观、预测市场、新闻、文本）。

| 数据集 | 资产类别 | 类型 | 频率 | 标的数 | 覆盖范围 | 来源 | 获取方式 |
| ------------------------ | ------------ | ------------- | ------------ | ------- | --------- | ---------------- | ------ |
| ETF 资产池 | 股票 | 市场 | 日频 | 100 | 2006-2025 | Yahoo Finance | No |
| 美国股票 | 股票 | 市场 | 日频 | 3,199 | 1962-2018 | NASDAQ DL | Free |
| S&P 500 Bars | 股票 | 市场 | 日频 | 638 | 2017-2021 | AlgoSeek | No |
| S&P 500 期权 | 股票 | 市场 | 日频 | 634 | 2017-2021 | AlgoSeek | Convert |
| NASDAQ-100 Bars | 股票 | 市场 | 分钟 | ~100 | 2020-2021 | AlgoSeek | Convert |
| TAQ 逐笔数据 | 股票 | 市场 | 逐笔 | 1 | 2020 年 3 月 | AlgoSeek | Unzip |
| MBO 逐笔数据 | 股票 | 市场 | 逐笔 | 1 | 2024 年 11 月 | Databento | Manual |
| NASDAQ ITCH | 股票 | 市场 | 逐笔 | 全部 | 不定 | NASDAQ FTP | No |
| IEX DEEP/TOPS | 股票 | 市场 | 逐笔 | 全部 | 不定 | IEX 公开数据 | No |
| SEC XBRL 基本面 | 股票 | 基本面 | 季度 | 20 | 2022-2024 | SEC EDGAR | No |
| SEC 10-K (SP100) | 股票 | 基本面 | 年度 | ~100 | 2020-2025 | SEC EDGAR | No |
| SEC 10-Q MD&A (SP500) | 股票 | 基本面 | 季度 | ~600 | 2017-2021 | SEC EDGAR | No |
| SEC 8-K (SP100) | 股票 | 基本面 | 事件 | ~100 | 2024-2025 | SEC EDGAR | No |
| 13F 机构持仓 | 股票 | 持仓 | 季度 | 10 家机构 | 滚动 | SEC EDGAR | No |
| Form 4 内部人交易 | 股票 | 持仓 | 事件 | 不定 | 不定 | SEC EDGAR | No |
| 公司特征 | 股票 | 打包数据 | 月频 | 匿名 | 1967-2016 | GitHub | No |
| CME 期货 | 期货 | 市场 | 日频／小时 | 30 | 2011-2025 | Databento | Paid |
| CFTC Commitment of Traders | 期货 | 持仓 | 周频 | 25+ | 2020-2025 | CFTC 公开数据 | No |
| 加密资产永续合约 | 加密资产 | 市场 | 1h | 19 | 2020-2025 | Binance 公开数据 | No |
| 加密资产溢价 | 加密资产 | 市场 | 8h | 19 | 2020-2025 | Binance 公开数据 | No |
| DefiLlama TVL | 加密资产 | 链上 | 日频 | 链 | 不定 | DefiLlama | No |
| CoinGecko OHLCV | 加密资产 | 链上 | 日频 | 不定 | 365 天 | CoinGecko | No |
| 外汇货币对 | 货币 | 市场 | 4h／日频 | 20 | 2011-2025 | OANDA | Free |
| FF 因子 | 跨资产 | 因子 | 月频 | 5 | 1926 至今 | Ken French | No |
| AQR 因子 | 跨资产 | 因子 | 月频 | 8 | 不定 | AQR | No |
| FRED 宏观数据 | 跨资产 | 宏观 | 多种 | 40 | 2000-2025 | FRED | Free |
| Kalshi 事件 | 跨资产 | 预测 | 日频 | 不定 | 2021-2025 | Kalshi 公开数据 | No |
| Polymarket 事件 | 跨资产 | 预测 | 日频 | 不定 | 2020-2025 | Polymarket 公开数据 | No |
| FNSPID 新闻 | 跨资产 | 新闻 | 日频 | 4,775 | 1999-2023 | HuggingFace | No |
| Bloomberg 新闻归档 | 跨资产 | 新闻 | 日频 | 混合 | 2006-2013 | HuggingFace | No |
| Financial Phrasebank | 跨资产 | 文本 | 静态 | — | 不适用 | HuggingFace | No |

**获取方式说明。** `No`：随仓库提供，或由无需认证的脚本获取。`Free`：通过脚本下载，需要免费 API 密钥。`Paid`：通过脚本下载，使用计费 API，费用估计见各数据集说明。`Manual`：读者从托管 URL 或提供方门户下载，并将文件放到 `$ML4T_DATA_PATH` 下，不使用脚本；DataBento MBO 一次性下载的逐步说明见下文。`Convert`：AlgoSeek 公开托管归档，通过一个脚本将其转换为加载器读取的格式。`Unzip`：AlgoSeek 公开提供的文件已是符合加载器目录布局的 parquet，只需解压。后两项参见 [AlgoSeek 数据集](#algoseek-datasets)。

---

<a id="download-commands"></a>

## 下载命令

> **以下时间只是粗略的参考估计。** 实际耗时取决于带宽、提供方当前的速率限制以及磁盘速度，应视为大致量级，而非保证。

<a id="free-datasets-no-api-keys"></a>

### 免费数据集（无需 API 密钥）

```bash
# 一次下载全部免费数据集：约 4.1 GB、12 分钟，其中公司特征数据集占 4.0 GB。
# 不包含它时，全部数据约为 75 MB：
uv run python data/download_all.py --free-only
uv run python data/download_all.py --free-only --skip-firm-characteristics

# 单独下载数据集（从仓库根目录运行）
uv run python data/etfs/market/download.py                           # ~30s
uv run python data/crypto/market/download.py                         # ~10-15 分钟（见说明）
uv run python data/factors/ff_download.py                     # ~5s
uv run python data/factors/aqr_download.py                    # ~5s
uv run python data/equities/firm_characteristics/download.py  # 磁盘占用约 4.0 GB，远大于其他免费数据集；下载并转换（数分钟，取决于带宽）
uv run python data/futures/positioning/cot_download.py                    # ~2-3 分钟（CFTC CoT）
```

**加密资产数据下载耗时说明**：Binance 公开 API 每次请求最多返回 1,500 行，服务端响应时间约为 1 秒。下载 19 个标的的 5 年小时数据约需 700 次 API 调用。下载并行执行，并发数为 5，但总耗时仍需 10-15 分钟。这是 Binance 服务端的速率限制，不是程序缺陷。

如果结果中缺少某个标的，脚本会指出其名称，并以非零状态退出。重新运行会再次获取全部标的，并与磁盘上的已有数据合并，因此首次失败的标的可能在第二次运行中补齐；退出状态会根据合并后的数据计算，而非只看第二次运行的失败项。传入 `--allow-partial` 可保留已获取的内容，并以状态 0 退出。

<a id="free-api-key-required"></a>

### 需要免费 API 密钥

```bash
# FRED 宏观指标
uv run python data/macro/download.py

# 美国股票（NASDAQ Data Link，已冻结，截止于 2018 年）
uv run python data/equities/market/us_equities/download.py

# 外汇货币对（OANDA）
uv run python data/fx/market/download.py              # 每 4 小时（默认）
uv run python data/fx/market/download.py --daily      # 日频
```

<a id="paid-api-key-databento"></a>

### 付费 API 密钥（Databento）

```bash
# CME 期货：务必先估算成本！
uv run python data/futures/market/download.py --estimate-only
uv run python data/futures/market/download.py
```

<a id="manual-download-databento-download-center"></a>

### 手动下载（Databento Download Center）

第 3 章的 MBO 数据切片是 NVDA 在 2024 年 11 月的 10 个交易日数据，最适合从 Databento Download Center 一次性下载。总费用低于 $10，可由 Databento 给予新账号的 $125 免费额度覆盖，文件会保留供下载 30 天。

逐步操作说明见 `data/equities/market/microstructure/MBO_DOWNLOAD.md`。已有 `DATABENTO_API_KEY` 的用户也可使用 API 方案（`mbo_download.py`）。

<a id="algoseek-datasets"></a>

### AlgoSeek 数据集

本书使用四个 AlgoSeek 数据集。**其中三个公开发布于** <https://algoseek.com/ml-for-trading/>，提供直接下载链接，无需账号、API 密钥或许可申请。**第四个是 S&P 500 日频 bars，随本仓库提供**，因此无需获取或配置。

| 数据集 | 归档 | 大小 | 内容 |
| --- | --- | --- | --- |
| NASDAQ-100 分钟 bars | `nasdaq-100-constituents-taq-ext.zip` | 5.9 GB | 含盘前盘后时段的分钟 bars，最多 90 个字段，覆盖 2020-01-02 至 2021-12-31 的 505 天 |
| S&P 500 期权 | `options_daily_greeks_sp500.zip` | 14.1 GB | 含 Greeks 的日频期权链，覆盖 2017-2021 年的 1,259 天、634 个标的 |
| NASDAQ-100 TAQ 逐笔数据 | `symbol=AAPL.zip` | 67 MB | AAPL 在 2020-03-13 和 2020-03-16 的成交与 NBBO 报价事件，共 21,284,141 行 |
| S&P 500 日频 bars | *（位于本仓库）* | 8.6 MB | 含拆股因子的日频 OHLCV，638 个标的，2017-01-03 至 2021-12-31，共 635,703 行 |

两个大归档使用 CSV，而所有加载器都读取 parquet，因此从下载到 Notebook 之间需要进行一次转换：

```bash
# NASDAQ-100 分钟 bars -> equities/market/nasdaq100/minute_bars/
uv run python data/equities/market/algoseek_convert.py \
    --dataset nasdaq100-minute-bars --source ~/Downloads/nasdaq-100-constituents-taq-ext.zip

# S&P 500 原始期权链 -> equities/market/sp500/options/
uv run python data/equities/market/algoseek_convert.py \
    --dataset sp500-options --source ~/Downloads/options_daily_greeks_sp500.zip

# 然后构建期权 Notebook 实际加载的内容
uv run python data/equities/market/sp500/build_options_eda.py
uv run python data/equities/market/sp500/build_options_straddles_raw.py
uv run python data/equities/market/sp500/materialize_options.py
```

`--source` 也接受已经解压的目录；对于期权归档，这样会快得多，因为其中有 1,275,314 个 gzip 文件，直接从 zip 中读取时，每次打开都要付出访问归档索引的开销。两种转换都支持续跑，中断后会从停止处继续：期权转换从最后写入的日期继续，NASDAQ-100 转换则从最后暂存的日期继续，即使该日期位于月中。

**转换至少需要 2 GB 内存，期权归档需要 3 GB。** 在 2 GB 容器内测得，NASDAQ-100 全部 24 个月转换的内存峰值为 1.4 GB：解析后一天的数据约为 50 MB，一个组装批次为数百 MB，其余由解释器及导入项占用。期权归档在开始解析前还会额外占用约 0.9 GB，因为按日从 zip 中读取时，需要在内存中保留其 1,275,314 个成员的索引；先解压既能避免这部分占用，也更快。Docker 下实际适用的是 Docker Desktop 自身分配的内存上限（Settings -> Resources -> Memory），而非宿主机内存；某些安装的默认上限低到足以使运行停止。因内存不足而被终止的转换不会打印信息，并以状态 137 退出，因为这种终止不会留下 traceback；如果运行在无报错的情况下停止，应先检查退出状态。

TAQ 逐笔数据已经是 parquet，目录布局也符合加载器扫描方式，因此只需解压。请明确指定归档成员：Dropbox 在该归档中写入了一项多余的根目录条目，不加 `"*.parquet"` 解压会产生警告，并以状态 2 退出：

```bash
unzip -q "symbol=AAPL.zip" "*.parquet" \
    -d "$ML4T_DATA_PATH/equities/market/microstructure/trade_and_quotes/symbol=AAPL"
```

分钟 bar 归档不能替代逐笔数据。尽管名称中含有 `taq-ext`，它实际上是包含报价信息的 bar 聚合数据，而重建订单簿需要单独的事件。

S&P 500 日频 bars 无需任何额外步骤。`ML4T_DATA_PATH` 默认指向这个 `data/` 目录；即使你将 `ML4T_DATA_PATH` 指向其他位置，加载器仍会回退到仓库副本：

```python
from data import load_sp500_daily_bars
bars = load_sp500_daily_bars(symbols=["AAPL"], start_date="2020-01-01")
```

<a id="attribution"></a>

#### 来源与署名

`data/equities/market/sp500/daily_bars.parquet` 中的 S&P 500 日频 bars 版权归 AlgoSeek LLC 所有，经 AlgoSeek 许可在此再分发给 *Machine Learning for Trading* 的读者。AlgoSeek 保留数据的全部权利；发布任何基于这些数据的内容时，请注明来源为 AlgoSeek（<https://algoseek.com>）。这一要求同样适用于从上述页面下载的三个数据集。

<a id="update-existing-data"></a>

### 更新已有数据

将数据集扩展到默认结束日期之后：

```bash
uv run python data/download_all.py --update
```

---

<a id="using-loaders"></a>

## 使用加载器

所有加载器都可从 `data` 导入，并返回 Polars DataFrame：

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

# 所有加载器都支持筛选
df = load_etfs(symbols=["SPY", "QQQ"], start_date="2020-01-01")

# 期货使用 'products'，而非 'symbols'
futures = load_cme_futures(products=["ES", "NQ"], start_date="2020-01-01")

# 测试模式：限制为随机选取的 N 个标的（由随机种子确定）
df = load_etfs(max_symbols=15)
```

缺少数据时，加载器会抛出 `DataNotFoundError`，并附带下载说明。

---

<a id="api-keys"></a>

## API 密钥

开始时不需要这些密钥。执行 `cp .env.example .env` 后，上表中的免费数据集即可直接下载；等章节要求使用需要密钥的数据源时，再回到这里。

<a id="no-sign-up-at-all"></a>

### 完全无需注册

| 提供方 | 变量 | 填写内容 |
| -------- | ----------------- | ---------------------------- |
| SEC | `EDGAR_IDENTITY` | 你自己的姓名和电子邮件 |

SEC 要求每个 EDGAR 请求提供真实的 `User-Agent`，并会拦截占位邮箱地址，因此这不是密钥，也无需注册。在 `.env` 中填写 `EDGAR_IDENTITY=Jane Doe jane@example.org` 即完成设置。若为空，Ch04 NB02 和 NB14、Ch22 NB01，以及 `form4_download.py`、`filings_download.py` 脚本都会拒绝运行。这里其他使用 SEC 衍生数据的数据集均为已提交快照，不需要额外设置。

<a id="free-api-keys"></a>

### 免费 API 密钥

| 提供方 | 变量 | 注册地址 |
| ---------------- | ---------------- | ------------------------------------------------- |
| FRED | `FRED_API_KEY` | https://fred.stlouisfed.org/docs/api/api_key.html |
| NASDAQ Data Link | `QUANDL_API_KEY` | https://data.nasdaq.com/sign-up |
| OANDA | `OANDA_API_KEY` | https://www.oanda.com/ |

<a id="paid-api-keys"></a>

### 付费 API 密钥

| 提供方 | 变量 | 费用 |
| --------- | ------------------- | ---------------- |
| Databento | `DATABENTO_API_KEY` | $125 免费额度 |

<a id="configuration"></a>

### 配置

在从 `.env.example` 复制得到的 `.env` 中，填写需要的各项：

```bash
# 无需注册，填写你自己的姓名和电子邮件
EDGAR_IDENTITY=Jane Doe jane@example.org

# 免费 API 密钥
FRED_API_KEY=your-fred-key
QUANDL_API_KEY=your-nasdaq-key
OANDA_API_KEY=your-oanda-key

# 付费
DATABENTO_API_KEY=db-your-key
```

除非将数据集放在另一块磁盘，否则请保持 `ML4T_DATA_PATH` 的注释状态。默认使用本仓库自身的 `data/` 文件夹，对每章都适用。

本地 `uv` 方案中，导入 `utils` 会加载 `.env`，从而让 Notebook 获得其中的配置；修改值后会在下次内核重启时生效。Docker 方案中，Compose 在*创建*容器时读取 `.env`，因此需要停止 Jupyter Lab，再次运行 `docker compose up ml4t`。`docker compose restart` 不会读取新值。

---

<a id="directory-structure"></a>

## 目录结构

每个数据集目录都是自包含的：提供下载脚本、加载器（或重新导出父级加载器）、`DataNotFoundError` 会引导读者查阅的完整说明 README，以及可选的配置和探索 Notebook。

数据按**资产类别 × 数据类型**组织，与第 2／4 章分类体系一致。每类资产都有用于 OHLCV 类数据的 `market/`，并可选提供 `fundamentals/`、`positioning/` 或其他特定类型子目录。跨资产数据集（`factors/`、`macro/`、`prediction_markets/`、`alternative/`）放在顶层。

```
data/
├── __init__.py              # 所有加载器的统一导入入口
├── exceptions.py            # DataNotFoundError, DownloadError, MissingDependencyError
├── download_all.py          # 下载编排器
├── README.md                # 本文件
│
├── equities/                # 美国股票
│   ├── market/              # us_equities、sp500（日频 + 期权）、nasdaq100、microstructure
│   ├── fundamentals/        # 10-K／10-Q／8-K 申报文件、XBRL 财务数据
│   ├── positioning/         # 13F 机构持仓、Form 4 内部人交易
│   ├── firm_characteristics/  # Chen-Pelger-Zhu 面板（独立打包的数据集）
│   └── loader.py            # 所有股票加载器集中在一个模块中
│
├── futures/                 # CME 期货
│   ├── market/              # Databento 连续合约与单个合约
│   ├── positioning/         # CFTC Commitment of Traders（CoT）
│   └── loader.py
│
├── crypto/                  # 加密资产
│   ├── market/              # Binance 永续合约 OHLCV 与溢价指数
│   ├── onchain/             # DefiLlama TVL + CoinGecko OHLCV
│   └── loader.py
│
├── fx/market/               # 外汇货币对（OANDA）
├── etfs/market/             # ETF 资产池（Yahoo）
│
├── factors/                 # Fama-French、AQR（跨资产、学术）
├── macro/                   # FRED 宏观指标（跨资产）
├── prediction_markets/      # Kalshi + Polymarket 事件
│
└── alternative/             # 跨资产的第三方另类数据
    ├── news/                # Bloomberg、FNSPID
    └── text/                # Financial Phrasebook 情感分析基准
```

每个子目录负责自身数据的生命周期。读者打开任意末级目录的 README，就能找到下载命令和文件布局，无需再查顶层文档。

<a id="equities-loaders-all-in-equitiesloaderpy"></a>

### 股票加载器（全部位于 `equities/loader.py`）

**市场数据（OHLCV、微观结构、期权）：**

| 加载器 | 数据集 | 来源 |
| ------ | ------- | ------ |
| `load_sp500_index()` | S&P 500 指数 OHLCV（1980-2025） | 随仓库提供 |
| `load_us_equities()` | 3,199 只美国股票（1962-2018） | NASDAQ DL |
| `load_sp500_daily_bars()` | S&P 500 日频 OHLCV（638 个标的，2017-2021） | AlgoSeek，随仓库提供 |
| `load_sp500_options()` | 原始期权链（旧版） | AlgoSeek |
| `load_sp500_options_eda()` | 期权 EDA 切片（8 个标的，2019-2020） | AlgoSeek（精简版） |
| `load_sp500_options_straddles_raw()` | ATM 区间内的原始期权链，保留生命周期（2017-2021） | AlgoSeek（精简版） |
| `load_sp500_options_surface()` | 日频 IV 曲面汇总 | 物化生成 |
| `load_sp500_options_straddles()` | 日频 ATM 跨式组合 | 物化生成 |
| `load_nasdaq100_bars()` | NASDAQ-100 bars（默认分钟频率；支持重采样、报价和完整微观结构） | AlgoSeek |
| `load_nasdaq100_taq()` | TAQ 逐笔数据（AAPL，2020-03-13／2020-03-16） | AlgoSeek |
| `load_mbo_data()` | MBO 订单簿数据 | Databento |
| `load_nasdaq_itch()` | NASDAQ ITCH 消息 | NASDAQ FTP |
| `load_iex_hist()` | IEX DEEP/TOPS 数据 | IEX（免费） |

**基本面数据（SEC 申报文件 + XBRL）：**

| 加载器 | 数据集 | 来源 |
| ------ | ------- | ------ |
| `load_sp500_10q_mda()` | S&P 500 的 10-Q MD&A 文本（2017-2021） | SEC EDGAR |
| `load_sec_filings(form_type)` | 10-K／10-Q／8-K 汇总文本 | SEC EDGAR |
| `resolve_sec_filings_dir()` | 按股票代码组织的申报文件目录（Ch22 RAG） | SEC EDGAR |
| `load_sec_xbrl_fundamentals()` | XBRL 财务事实（CIK × 季度 × 概念） | SEC XBRL Frames |

**持仓数据（13F）：**

| 加载器 | 数据集 | 来源 |
| ------ | ------- | ------ |
| `load_institutional_holdings_13f()` | 13F 持仓（按 cik，10 个精选管理机构） | SEC EDGAR |
| `load_13f_bulk_holdings(quarter)` | 13F 全量范围（每季度约 3M 行） | SEC 批量数据 |
| `load_13f_stock_features()` | 股票层面特征（广度、集中度） | 派生 |
| `load_13f_edges()` | 机构 → 股票边列表（图） | 派生 |

**公司特征（打包数据集）：**

| 加载器 | 数据集 | 来源 |
| ------ | ------- | ------ |
| `load_firm_characteristics()` | Chen-Pelger-Zhu 面板（约 180 个特征，收益 + 会计数据） | GitHub |

---

<a id="storage-requirements"></a>

## 存储要求

每行都是一套完整配置，而不是在上一行基础上的增量。前三行在全新安装环境中测得；其下列出的是需要额外叠加的单个数据集大小。

| 配置 | 内容 | 大小 | 获取方式 |
|---|---|---|---|
| 最小配置 | ETF、加密资产、因子（Fama-French + AQR） | ~70 MB | 上述各数据集的独立下载脚本 |
| 免费数据，不含公司特征 | 最小配置 + CFTC CoT、预测市场 | ~75 MB | `--free-only --skip-firm-characteristics` |
| **免费数据** | **上一行 + 公司特征** | **~4.1 GB** | **`--free-only`** |

`--free-only` 覆盖七个数据集，**不包括**宏观或外汇数据；章节需要时，再用各自的脚本获取。

| 可叠加到任意配置上的数据 | 大小 |
|---|---|
| 美国股票 | ~670 MB |
| CME 期货 | ~85 MB |
| AlgoSeek NASDAQ-100 分钟 bars | 归档 5.9 GB，转换后 3.5 GB |
| AlgoSeek TAQ 逐笔数据 | 67 MB，无需转换 |
| AlgoSeek S&P 500 期权 | 归档 14.1 GB；原始转换过程占用达到峰值，Notebook 读取的切片为 1.7 GB |
| ITCH、MBO | ~1 GB，再加每个 ITCH 日期 4-6 GB |

S&P 500 日频 bars 不在此表中，因为它们随仓库提供。各 AlgoSeek 归档转换完成后即可删除，此后不会再读取；转换器会根据已经写出的内容续跑。

多数读者最终会使用**免费数据**这一行，因为 README 要求运行 `--free-only`。它之所以是 4.1 GB 而非 75 MB，完全是因为公司特征数据集：该数据集单独就占 4.0 GB，其中 3.5 GB 是 `dl_asset_pricing` 源归档。

以上仅为数据大小。`uv` 环境在 Linux 上还需约 11 GB，在 macOS 上约 3 GB；克隆的 Git 历史约为 0.9 GB。

---

<a id="canonical-schema"></a>

## 规范数据结构

所有加载器返回的数据均使用一致的列名：

- **实体列**：`symbol`（例外：CME 期货使用 `product`）
- **时间列**：`timestamp`（适用于全部频率：日频、小时、分钟、逐笔）

Notebook 应始终使用这些规范名称。如果旧数据文件仍使用 `asset`、`date`、`ticker` 或 `pair` 等旧名称，加载器会自动将其规范化。
