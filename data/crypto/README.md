<a id="crypto-perpetuals--premium-index-binance"></a>

# 加密货币永续合约与溢价指数（Binance）

20 个主要加密货币永续合约，包含 1 小时 OHLCV 和每 8 小时的溢价指数。现货与永续合约的
基差（溢价指数）驱动资金费支付；该数据集用于第 12、17 章的资金费率套利案例。

<a id="dataset"></a>

## 数据集

- **来源**：Binance USDT 保证金期货公共市场数据 REST 端点（`/fapi/v1/klines`、`/fapi/v1/premiumIndexKlines`）。
- **覆盖区间**：2021-01-01 至今。
- **标的**：20 个永续合约，按主流币、DeFi 和 Layer-1 分组。
- **磁盘占用**：约 37 MB，包括永续合约与溢价指数、Hive 分区文件与汇总 parquet。
- **运行时间**：完整刷新约 8-12 分钟。下载覆盖 20 个标的的 1 小时 K 线；Binance 限流为每分钟 2,400 请求权重单位。
- **API 密钥**：不需要（公共端点；见 https://developers.binance.com/docs/derivatives/usds-margined-futures）。
- **许可与署名**：Binance 公共市场数据可按 Binance API Terms 用于个人研究（https://www.binance.com/en/support/announcement/binance-api-terms-and-conditions-edff9a85aff24eb6afbe15fbe7cc5c47）。不得将原始 OHLCV 作为产品再分发；可以发布派生分析。

<a id="symbols"></a>

## 标的列表

| 分组 | 标的（20 个） |
| --- | --- |
| 主流币 | BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT, XRPUSDT, DOGEUSDT, ADAUSDT, AVAXUSDT, DOTUSDT, MATICUSDT |
| DeFi | LINKUSDT, UNIUSDT, AAVEUSDT, MKRUSDT, COMPUSDT |
| Layer-1 公链 | ATOMUSDT, NEARUSDT, APTUSDT, SUIUSDT, INJUSDT |

<a id="download"></a>

## 下载

```bash
uv run python data/crypto/market/download.py              # 下载永续合约与溢价指数
uv run python data/crypto/market/download.py --dry-run    # 仅预览下载计划
```

`$ML4T_DATA_PATH/crypto/` 下的输出布局：

```
perps_1h.parquet                           # 汇总后的 1 小时 OHLCV，加载函数读取目标
premium_index_8h.parquet                   # 汇总后的 8 小时溢价指数，加载函数读取目标
ohlcv_1h/symbol=<SYM>/data.parquet         # 按标的进行 Hive 分区的 1 小时 OHLCV
premium_index/symbol=<SYM>/data.parquet    # 按标的进行 Hive 分区的溢价指数
crypto_dictionary.parquet                  # 标的元数据：基础币种、分组、上市日期
perps_1h_profile.json                      # 汇总统计
premium_index_8h_profile.json
config.yaml                                # 标的列表、日期范围与 API 端点配置
```

<a id="loading"></a>

## 加载

```python
from data import load_crypto_perps, load_crypto_premium

ohlcv = load_crypto_perps()                                    # 全部 20 个标的，1 小时 K 线
ohlcv = load_crypto_perps(symbols=["BTCUSDT", "ETHUSDT"])
ohlcv = load_crypto_perps(start_date="2024-01-01")

premium = load_crypto_premium()                                # 全部 20 个标的，8 小时溢价指数
premium = load_crypto_premium(symbols=["BTCUSDT"])
```

规范数据结构：

<a id="perpetual-ohlcv"></a>

### 永续合约 OHLCV
| 列名        | 类型     | 说明                    |
| ----------- | -------- | ----------------------- |
| `symbol`    | String   | 永续合约代码            |
| `timestamp` | Datetime | K 线时间戳（UTC）       |
| `open`      | Float    | 开盘价                  |
| `high`      | Float    | 最高价                  |
| `low`       | Float    | 最低价                  |
| `close`     | Float    | 收盘价                  |
| `volume`    | Float    | 成交量                  |

<a id="premium-index"></a>

### 溢价指数
| 列名                   | 类型     | 说明                            |
| ---------------------- | -------- | ------------------------------- |
| `symbol`               | String   | 永续合约代码                    |
| `timestamp`            | Datetime | 资金费时间戳（UTC）             |
| `premium_index_open`   | Float    | 资金费周期开始时的溢价指数      |
| `premium_index_high`   | Float    | 溢价指数最高值                  |
| `premium_index_low`    | Float    | 溢价指数最低值                  |
| `premium_index_close`  | Float    | 资金费周期结束时的溢价指数      |

<a id="consumers"></a>

## 使用方

- **第 2 章**：`10_crypto_premium_eda.py`。
- **第 6 章**：`02_crypto_premium_setup.py`（策略定义）。
- **第 8 章**：`04_fundamentals_macro_calendar.py`、`07_event_studies.py`。
- **第 12 章**：`01_funding_rate_alpha.py`。
- **第 16 章**：`04_single_asset_ml4t_backtest.py`、`09_performance_reporting.py`。
- **`case_studies/crypto_perps_funding/`**：完整的资金费率套利流程
  （`01_feasibility_analysis.py` → `19_strategy_analysis.py`）。
