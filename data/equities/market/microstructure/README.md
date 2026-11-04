<a id="equity-microstructure-data"></a>

# 股票微观结构数据

第 3 章及相关章节使用的逐笔市场微观结构数据。这里包含四个独立数据源，粒度、
覆盖范围和成本各不相同。

| 数据集 | 粒度 | 来源 | 访问方式 | 磁盘占用 |
|---------|-------------|--------|--------|------|
| [Trade & Quotes (TAQ)](#trade--quotes-taq) | 逐笔（成交与 NBBO 报价） | AlgoSeek 精简版 | 解压即可，无需账号 | 67 MB |
| [Market by Order (MBO)](#market-by-order-mbo) | 逐订单 | Databento `XNAS.ITCH` | 付费（约 5 美元，免费额度足以覆盖） | 约 1 GB |
| [NASDAQ ITCH](#nasdaq-itch) | 原始二进制（全部消息） | NASDAQ 公共 FTP | 免费 | 每日 4-6 GB |
| [IEX HIST](#iex-hist) | 逐笔（TOPS / DEEP） | IEX 公开数据 | 免费 | 每日 150 MB - 10 GB |

每个加载函数都位于 `data/equities/loader.py`，缺少数据时会抛出 `DataNotFoundError`，并打印可直接运行的下载命令。

<a id="trade--quotes-taq"></a>

## 成交与报价（TAQ）

AlgoSeek TAQ 精简切片包含 AAPL 在 2020-03-13（压力发生前）和 2020-03-16
（COVID 暴跌日）的数据。两天数据保留原始 Hive 目录结构，因此可使用与完整商业数据
相同的加载函数。

| 属性 | 取值 |
|----------|-------|
| **来源** | AlgoSeek — <https://algoseek.com/ml-for-trading/>，无需账号或 API 密钥 |
| **频率** | 逐笔（成交与 NBBO 报价事件） |
| **日期** | 2020-03-13、2020-03-16 |
| **标的** | AAPL |
| **行数** | 共 21,284,141 个事件，两日分别为 13,651,726 和 7,632,415 个 |
| **字段** | `timestamp`（µs）、`symbol`、`event_type`、`price`、`quantity`、`exchange`、`conditions` |
| **许可** | 商业数据，精简切片按读者许可再分发 |

下载文件为 `symbol=AAPL.zip`（67 MB）。其中已经是 parquet 文件，目录布局也符合加载函数的扫描规则，
因此无需转换。解压时应指定成员文件：Dropbox 会在压缩包中写入一个多余的根目录条目，
若不指定 `"*.parquet"`，解压程序虽会提取文件，仍会发出警告并以状态码 2 退出：

```bash
unzip -q "symbol=AAPL.zip" "*.parquet" \
    -d "$ML4T_DATA_PATH/equities/market/microstructure/trade_and_quotes/symbol=AAPL"
```

NASDAQ-100 分钟 K 线压缩包不能替代这份数据。尽管名称中含有 "taq-ext"，其中仍是包含报价信息的分钟级聚合数据，
如 `OpenBidPrice`、`TradeAtBid`、`NBBOQuoteCount` 等，而非逐个事件，无法据此重建订单簿。
该压缩包应转换为分钟 K 线数据集，参见 [AlgoSeek 数据集](../../../README.md#algoseek-datasets)。

```python
from data import load_nasdaq100_taq
df = load_nasdaq100_taq(symbols=["AAPL"])
```

生成精简切片的重新编码脚本为 [`build_taq_slim.py`](build_taq_slim.py)，使用 zstd level 22，
且不改变字段结构。

**Notebooks**: `03_market_microstructure/11_algoseek_taq_eda.py`,
`03_market_microstructure/12_algoseek_taq_lob_reconstruction.py`.

<a id="market-by-order-mbo"></a>

## 逐笔委托（MBO）

Databento `XNAS.ITCH` 的 MBO 数据包含 NVDA 在 2024 年 11 月的 10 个交易日。
数据保留新增、撤单、修改、执行、成交等完整订单级消息，用于重建订单簿。

| 属性 | 取值 |
|----------|-------|
| **来源** | Databento Download Center 或 API |
| **频率** | 逐笔、逐订单 |
| **日期** | 2024-11-04 至 2024-11-15 |
| **标的** | NVDA |
| **磁盘占用** | 约 1 GB |
| **成本** | 约 5 美元，低于 10 美元；新账号提供 125 美元免费额度 |
| **字段** | `ts_event`、`symbol`、`action`、`side`、`price`、`size`、`order_id`、`flags` |
| **许可** | 按任务付费，禁止再分发原始数据 |

**优先使用手动下载**：点击式 Databento Download Center 步骤见 [`MBO_DOWNLOAD.md`](MBO_DOWNLOAD.md)。

API 驱动替代方案（需要 `DATABENTO_API_KEY`）：

```bash
# 务必先估算，避免意外扣费
uv run python data/equities/market/microstructure/mbo_download.py --estimate-only
uv run python data/equities/market/microstructure/mbo_download.py
```

```python
from data import load_mbo_data
df = load_mbo_data(symbols=["NVDA"])
files = load_mbo_data(symbols=["NVDA"], list_files=True)  # 返回文件列表，按需读取
```

**Notebooks**: `03_market_microstructure/08_databento_lob_reconstruction.py`,
`09_databento_mbo_analysis.py`, `17_databento_bar_sampling.py`.

## NASDAQ ITCH

来自 NASDAQ 公共 FTP 镜像的原始 TotalView-ITCH 消息流，包含新增订单、撤单、删除、
执行、成交、不平衡与状态变更等全部订单簿消息。

| 属性 | 取值 |
|----------|-------|
| **来源** | NASDAQ 公共 FTP（`emi.nasdaq.com`） |
| **频率** | 逐笔，全部消息类型 |
| **日期** | 多个样本日期，默认为 2020-01-30 |
| **磁盘占用** | 压缩二进制文件每日 4-6 GB |
| **成本** | 免费 |
| **许可** | NASDAQ ITCH Specification，教育用途不受限制 |

```bash
uv run python data/equities/market/microstructure/nasdaq_itch_download.py --list
uv run python data/equities/market/microstructure/nasdaq_itch_download.py --date 01302020
```

```python
from data import load_nasdaq_itch
messages = load_nasdaq_itch(date="20200130", msg_type="trade")
```

下载文件为原始二进制格式；解析由下载脚本完成，结果写入
`equities/market/microstructure/nasdaq_itch/messages/`。

**Notebook**：`03_market_microstructure/01_itch_parser.py` 至
`07_itch_stylized_facts.py`，以及 `14_itch_bar_sampling.py`、
`15_itch_lee_ready.py` 和 `16_itch_information_bars.py`。

## IEX HIST

IEX 交易所历史数据以 T+1 更新，并保留滚动 12 个月窗口。TOPS 只含最优买卖报价，
文件较小；DEEP 包含完整深度，是重建限价订单簿所需的数据源。

| 属性 | 取值 |
|----------|-------|
| **来源** | IEX 公开数据（iextrading.com/trading/market-data） |
| **频率** | 逐笔；TOPS 含 BBO 与成交，DEEP 含完整深度更新 |
| **保留期** | 滚动 12 个月 |
| **磁盘占用** | TOPS 每日约 150-500 MB；DEEP 每日约 5-10 GB |
| **成本** | 免费 |
| **许可** | [IEX Historical Data Terms of Use](https://www.iexexchange.io/legal/hist-data-terms)，使用时需要注明来源 |

```bash
uv run python data/equities/market/microstructure/iex_download.py --list
uv run python data/equities/market/microstructure/iex_download.py --smallest     # 下载较小的 TOPS 样本
uv run python data/equities/market/microstructure/iex_download.py --date 20241220 --deep
```

```python
from data import load_iex_hist
df = load_iex_hist(feed="tops", data_type="trades", symbols=["AAPL"])
raw = load_iex_hist(feed="deep", get_raw_files=True)  # 返回 pcap 路径，供自定义解析
```

原始 pcap 文件必须先解析才能使用。IEX 限价订单簿重建 notebook 会完成解析，并将结果
写入标准的 `iex/{feed}/parsed/` 目录。

**Notebooks**: `03_market_microstructure/10_iex_lob_reconstruction.py`.

<a id="expected-on-disk-layout"></a>

## 预期磁盘布局

```text
equities/market/microstructure/
├── trade_and_quotes/                   # AlgoSeek TAQ，加载函数扫描的目录
│   └── symbol={SYMBOL}/date={YYYYMMDD}.parquet    # 发布的切片为 symbol=AAPL
├── market_by_order/
│   └── {SYMBOL}/xnas-itch-{YYYYMMDD}.mbo.dbn.parquet
├── nasdaq_itch/
│   ├── raw/{date}.bin.gz               # 下载的二进制文件
│   └── messages/{msg_type}/{date}.parquet    # 解析结果
└── iex/
    ├── tops/{YYYYMMDD}.pcap.gz
    ├── tops/parsed/                    # 由 10_iex_lob_reconstruction.py 写入
    ├── deep/{YYYYMMDD}.pcap.gz
    └── deep/parsed/
```

<a id="dataset-card"></a>

## 数据集卡片

运行可执行数据集卡片，集中查看各数据源：

```bash
uv run python data/equities/market/microstructure/dataset_card.py
```

<a id="loader-surface"></a>

## 加载函数接口

| 加载函数 | 返回值 | DataNotFoundError 打印的提示 |
|--------|---------|--------------------------|
| `load_nasdaq100_taq(symbols=...)` | DataFrame（逐笔事件） | 下载链接与 `unzip` 命令行 |
| `load_mbo_data(symbols=..., list_files=...)` | DataFrame 或 list[Path] | `mbo_download.py --estimate-only` |
| `load_nasdaq_itch(date=..., msg_type=...)` | DataFrame | `nasdaq_itch_download.py --date ...` |
| `load_iex_hist(feed=..., data_type=..., symbols=..., get_raw_files=...)` | DataFrame 或 list[Path] | `iex_download.py --smallest` 或 `--deep` |
