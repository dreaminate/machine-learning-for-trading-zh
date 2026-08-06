# 股票微观结构数据

第 3 章及相关章节使用的 tick 级市场微观结构数据。这里包含四个独立数据源，粒度、
覆盖范围和成本各不相同。

| 数据集 | 粒度 | 来源 | 访问方式 | 磁盘占用 |
|---------|-------------|--------|--------|------|
| [Trade & Quotes（TAQ）](#trade--quotes-taq) | tick，成交与 NBBO 报价 | AlgoSeek 精简版 | 手动获取 reader package | 约 87 MB |
| [Market by Order（MBO）](#market-by-order-mbo) | 逐订单 | Databento `XNAS.ITCH` | 付费，约 5 美元，可由免费额度覆盖 | 约 1 GB |
| [NASDAQ ITCH](#nasdaq-itch) | 原始二进制，包含全部消息 | NASDAQ 公共 FTP | 免费 | 每日 4-6 GB |
| [IEX HIST](#iex-hist) | tick，TOPS / DEEP | IEX public | 免费 | 每日 150 MB-10 GB |

每个 loader 都位于 `data/equities/loader.py`，缺少数据时会抛出 `DataNotFoundError`，并打印可直接运行的下载命令。

## Trade & Quotes（TAQ）

AlgoSeek TAQ 精简切片包含 AAPL 在 2020-03-13（压力发生前）和 2020-03-16
（COVID 暴跌日）的数据。两天数据保留原始 Hive 目录结构，因此可使用与完整商业数据
相同的 loader。

| 属性 | 取值 |
|----------|-------|
| **来源** | AlgoSeek 托管的精简 reader package |
| **频率** | tick，成交与 NBBO 报价事件 |
| **日期** | 2020-03-13、2020-03-16 |
| **标的** | AAPL |
| **行数** | 约 250 万条事件 |
| **字段** | `timestamp`（µs）、`symbol`、`event_type`、`price`、`quantity`、`exchange`、`conditions` |
| **许可** | 商业数据；精简切片按读者许可再分发 |

```bash
# 精简数据包下载地址与说明待发布
# 读者：获取 bundle 后解压到：
#   $ML4T_DATA_PATH/equities/market/microstructure/trade_and_quotes_slim/
```

```python
from data import load_nasdaq100_taq
df = load_nasdaq100_taq(symbol="AAPL")
```

生成精简切片的重新编码脚本为 [`build_taq_slim.py`](build_taq_slim.py)，使用 zstd level 22，
且不改变字段结构。

**配套 Notebook**：`03_market_microstructure/02_taq_microstructure.py`、`03_market_microstructure/03_taq_liquidity_fragmentation.py`。

## Market by Order（MBO）

Databento `XNAS.ITCH` 的 MBO schema 包含 NVDA 在 2024 年 11 月的 10 个交易日。
数据保留新增、撤单、修改、成交等完整订单级消息，用于重建订单簿。

| 属性 | 取值 |
|----------|-------|
| **来源** | Databento Download Center 或 API |
| **频率** | tick，逐订单 |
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

**Notebook**：`03_market_microstructure/04_order_book_reconstruction.py` 及后续订单簿分析。

## NASDAQ ITCH

来自 NASDAQ 公共 FTP 镜像的原始 TotalView-ITCH 消息流，包含新增订单、撤单、删除、
执行、成交、不平衡与状态变更等全部订单簿消息。

| 属性 | 取值 |
|----------|-------|
| **来源** | NASDAQ 公共 FTP（`emi.nasdaq.com`） |
| **频率** | tick，全部消息类型 |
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

**配套 Notebook**：`03_market_microstructure/05_itch_order_book.py`。

## IEX HIST

IEX 交易所历史数据以 T+1 更新，并保留滚动 12 个月窗口。TOPS 只含 top of book，
文件较小；DEEP 包含完整深度，是重建限价订单簿所需的数据源。

| 属性 | 取值 |
|----------|-------|
| **来源** | IEX public（iextrading.com/trading/market-data） |
| **频率** | tick；TOPS 含 BBO 与成交，DEEP 含完整深度更新 |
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

**配套 Notebook**：`03_market_microstructure/16_iex_lob_reconstruction.py`。

## 预期磁盘布局

```text
equities/market/microstructure/
├── trade_and_quotes_slim/              # AlgoSeek 精简版，loader 首选路径
│   └── symbol=AAPL/date={YYYYMMDD}.parquet
├── trade_and_quotes/                   # 完整 AlgoSeek TAQ，可选，schema 相同
│   └── symbol={SYMBOL}/date={YYYYMMDD}.parquet
├── market_by_order/
│   └── {SYMBOL}/xnas-itch-{YYYYMMDD}.mbo.dbn.parquet
├── nasdaq_itch/
│   ├── raw/{date}.bin.gz               # 下载的二进制文件
│   └── messages/{msg_type}/{date}.parquet    # 解析结果
└── iex/
    ├── tops/{YYYYMMDD}.pcap.gz
    ├── tops/parsed/                    # 由 16_iex_lob_reconstruction.py 生成
    ├── deep/{YYYYMMDD}.pcap.gz
    └── deep/parsed/
```

## 数据集卡片

运行可执行数据集卡片，集中查看各数据源：

```bash
uv run python data/equities/market/microstructure/dataset_card.py
```

## Loader 接口

| Loader | 返回值 | 缺少数据时的提示 |
|--------|---------|--------------------------|
| `load_nasdaq100_taq(symbol=...)` | DataFrame（tick 事件） | AlgoSeek reader package 获取说明 |
| `load_mbo_data(symbols=..., list_files=...)` | DataFrame 或 list[Path] | `mbo_download.py --estimate-only` |
| `load_nasdaq_itch(date=..., msg_type=...)` | DataFrame | `nasdaq_itch_download.py --date ...` |
| `load_iex_hist(feed=..., data_type=..., symbols=..., get_raw_files=...)` | DataFrame 或 list[Path] | `iex_download.py --smallest` 或 `--deep` |
