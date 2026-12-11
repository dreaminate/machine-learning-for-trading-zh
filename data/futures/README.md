<a id="cme-futures-databento"></a>

# CME 期货（Databento）

30 个 CME 期货品种，包含连续近月合约及其后两个期限，用于期限结构分析、持有收益（carry）策略
和 `cme_futures` 案例研究。数据同时提供日频与小时 K 线。

<a id="dataset"></a>

## 数据集

- **来源**：Databento 的 CME `GLBX.MDP3` 数据集。
- **覆盖区间**：2011-01-01 至今，提供小时频 OHLCV 与日频聚合数据。
- **品种**：30 个，覆盖股指、能源、金属、谷物、软商品、利率和货币。
- **合约排名**：每个品种包含成交量排名 V0、V1 和 V2，期限曲线需按合约月份另行排序。
- **磁盘占用**：总计约 400 MB，包括小时频 Hive 分区和日频汇总数据。
- **运行时间**：完整刷新约 20-40 分钟。Databento API 响应较快，主要耗时来自下载量，而非请求限流。
- **API 密钥**：需要 `DATABENTO_API_KEY`。
- **成本**：每个品种每年约 0.05-0.10 美元。30 个品种、15 年历史的完整刷新约需 20-50 美元。**务必**先运行 `--estimate-only`；新 Databento 账号提供 125 美元免费额度，足以下载默认的 ES、NQ、CL 演示切片，但不足以覆盖完整拉取。
- **许可与署名**：Databento 标准许可允许个人研究与分析；不得将原始时间序列作为产品再分发，可以发布派生分析。详见 https://databento.com/terms。

<a id="products"></a>

## 品种列表

| 分组 | 品种代码（30 个） |
| --- | --- |
| 股指 | ES, NQ, RTY, YM |
| 能源 | CL, NG, RB, HO, BZ |
| 金属 | GC, SI, HG, PL |
| 谷物 | ZC, ZW, ZS, ZM, ZL, ZO |
| 软商品 | KC, CT, SB, CC, OJ |
| 利率 | ZB, ZN, ZF, ZT |
| 货币 | 6E, 6J |

<a id="download"></a>

## 下载

```bash
# === 市场数据（Databento，付费；务必先估算成本）===

uv run python data/futures/market/download.py --estimate-only

uv run python data/futures/market/download.py                        # 完整下载
uv run python data/futures/market/download.py --product ES --product NQ
uv run python data/futures/market/download.py --start-date 2020-01-01 --end-date 2023-12-31

# 单独的 ES 和 CL 合约供 06_futures_continuous 重建换月。
# download.py 获取的连续序列已经换月，无法从中演示换月过程。

uv run python data/futures/market/databento_individual.py --estimate
uv run python data/futures/market/databento_individual.py              # ES 与 CL
uv run python data/futures/market/databento_individual.py --product ES

# 每年一个合约定义快照，包含代码、到期日、乘数和最小价格变动。
# 06_futures_continuous 使用其中的到期日期，下载约需几美分。

uv run python data/futures/market/databento_individual.py --definitions --estimate
uv run python data/futures/market/databento_individual.py --definitions

# CFTC CoT 持仓数据，免费、周频。

uv run python data/futures/positioning/cot_download.py               # 全部品种，2020 年至今
uv run python data/futures/positioning/cot_download.py --products ES,NQ,CL,GC --start-year 2010
```

`$ML4T_DATA_PATH/futures/` 下的输出布局：

```
market/
├── continuous/
│   ├── hourly/product=<PROD>/year=<YYYY>/data.parquet   # raw from Databento
│   └── daily/continuous_daily.parquet                   # session-aligned daily
├── individual/{PRODUCT}/data.parquet                    # 单合约换月演示
├── contract_definitions.parquet                         # 单独合约的到期日期
└── config.yaml                                          # 品种、成交量排名及 Databento 代码
positioning/
└── cot/{PRODUCT}.parquet                                # CFTC 交易者持仓报告
```

<a id="cftc-commitment-of-traders-free"></a>

## CFTC Commitment of Traders（免费）

周度持仓快照取自周二并在周五发布，按交易者类别拆分。第 4 章 NB10 使用该数据构造
市场情绪与持仓特征。

```python
from data.futures.loader import load_cot

df = load_cot(products=["ES"], start_date="2020-01-01", end_date="2024-12-31")
df = load_cot()  # 加载本地全部可用数据
```

数据结构包含 `product`、`report_type`、`report_date`、`open_interest`，以及各类交易者的
long/short/net 字段。金融期货使用 `dealer_*`、`asset_mgr_*`、`lev_money_*`；商品期货
使用 `commercial_*`、`managed_money_*`、`swap_*`。

<a id="loading"></a>

## 加载

```python
from data import load_cme_futures

df = load_cme_futures()                              # 日频、全部品种、近月及后两个期限
df = load_cme_futures(frequency="hourly")            # 小时频面板
df = load_cme_futures(products=["ES", "NQ", "CL"])
df = load_cme_futures(tenors=[0])                    # 仅近月合约
```

标准数据结构（Schema）：按全书命名约定，CME 使用 `product` 而不是 `symbol`。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `product` | String | CME 品种代码，例如 ES |
| `tenor` | Int | 0 为近月，1 为下一期限，2 为再下一期限 |
| `timestamp` | Datetime | K 线时间戳，日频或小时频 |
| `open` | Float | 开盘价 |
| `high` | Float | 最高价 |
| `low` | Float | 最低价 |
| `close` | Float | 收盘价 |
| `volume` | Int | 成交量 |

<a id="consumers"></a>

## 使用方

- **第 2 章**：`05_futures_session_aggregation.py`、`06_cme_futures_eda.py`。
- **第 6 章**：`03_cme_futures_setup.py`，定义持有收益（carry）策略。
- **第 12-17 章**：建模与回测。
- **`case_studies/cme_futures/`**：从 `01_feasibility_analysis.py` 到 `17_strategy_analysis.py` 的完整研究流程。
