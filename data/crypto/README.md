# 加密永续合约与 Premium Index（Binance）

20 个主要加密永续合约，包含 1 小时 OHLCV 和 8 小时 premium index。现货与永续合约的
基差（premium index）决定资金费率支付；该数据集用于第 12、17 章的资金费率套利案例。

## 数据集

- **来源**：Binance USDT 保证金期货公共市场数据 REST 端点（`/fapi/v1/klines`、`/fapi/v1/premiumIndexKlines`）。
- **覆盖区间**：2021-01-01 至今。
- **标的**：20 个永续合约，按主流币、DeFi 和 Layer-1 分组。
- **磁盘占用**：约 37 MB，包括 perps、premium、Hive 分区文件与汇总 parquet。
- **运行时间**：完整刷新约 8-12 分钟。下载覆盖 20 个标的的 1 小时 bar；Binance 限流为 2,400 weight/min。
- **API key**：不需要（public endpoints；见 https://developers.binance.com/docs/derivatives/usds-margined-futures）。
- **许可与署名**：Binance 公共市场数据可按 Binance API Terms 用于个人研究（https://www.binance.com/en/support/announcement/binance-api-terms-and-conditions-edff9a85aff24eb6afbe15fbe7cc5c47）。不得将原始 OHLCV 作为产品再分发；可以发布派生分析。

## 标的列表

| 分组 | 标的（20 个） |
| --- | --- |
| 主流币 | BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT, XRPUSDT, DOGEUSDT, ADAUSDT, AVAXUSDT, DOTUSDT, MATICUSDT |
| DeFi | LINKUSDT, UNIUSDT, AAVEUSDT, MKRUSDT, COMPUSDT |
| Layer-1 公链 | ATOMUSDT, NEARUSDT, APTUSDT, SUIUSDT, INJUSDT |

## 下载

```bash
uv run python data/crypto/market/download.py              # 下载 perps 与 premium index
uv run python data/crypto/market/download.py --dry-run    # 仅预览下载计划
```

`$ML4T_DATA_PATH/crypto/` 下的输出布局：

```
perps_1h.parquet                           # 汇总后的 1 小时 OHLCV，loader 读取目标
premium_index_8h.parquet                   # 汇总后的 8 小时 premium index，loader 读取目标
ohlcv_1h/symbol=<SYM>/data.parquet         # 按标的进行 Hive 分区的 1 小时 OHLCV
premium_index/symbol=<SYM>/data.parquet    # 按标的进行 Hive 分区的 premium index
crypto_dictionary.parquet                  # 标的元数据：base、group、listing date
perps_1h_profile.json                      # 汇总统计
premium_index_8h_profile.json
config.yaml                                # 标的列表、日期范围与 API 端点配置
```

## 加载

```python
from data import load_crypto_perps, load_crypto_premium

ohlcv = load_crypto_perps()                                    # 全部 20 个标的，1 小时 bar
ohlcv = load_crypto_perps(symbols=["BTCUSDT", "ETHUSDT"])
ohlcv = load_crypto_perps(start_date="2024-01-01")

premium = load_crypto_premium()                                # 全部 20 个标的，8 小时 premium
premium = load_crypto_premium(symbols=["BTCUSDT"])
```

标准数据结构（Schema）：

### 永续合约 OHLCV

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `symbol` | String | 永续合约标的 |
| `timestamp` | Datetime | bar 时间戳（UTC） |
| `open` | Float | 开盘价 |
| `high` | Float | 最高价 |
| `low` | Float | 最低价 |
| `close` | Float | 收盘价 |
| `volume` | Float | 成交量 |

### Premium Index 数据

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `symbol` | String | 永续合约标的 |
| `timestamp` | Datetime | 资金费率时间戳（UTC） |
| `premium_index_open` | Float | 资金费率区间起点的 premium index |
| `premium_index_high` | Float | premium index 最高值 |
| `premium_index_low` | Float | premium index 最低值 |
| `premium_index_close` | Float | 资金费率区间终点的 premium index |

## 使用方

- **第 2 章**：`10_crypto_premium_eda.py`。
- **第 6 章**：`02_crypto_premium_setup.py`，定义交易策略。
- **第 8 章**：`04_fundamentals_macro_calendar.py`、`07_event_studies.py`。
- **第 12 章**：`01_funding_rate_alpha.py`。
- **第 16 章**：`04_single_asset_ml4t_backtest.py`、`09_performance_reporting.py`。
- **`case_studies/crypto_perps_funding/`**：从 `01_feasibility_analysis.py` 到 `17_strategy_analysis.py` 的完整资金费率套利研究流程。
