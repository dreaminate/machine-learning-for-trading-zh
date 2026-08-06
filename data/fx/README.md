# FX 货币对（OANDA）

20 个主要 FX 货币对，提供日频和 4 小时频 bar。用于货币动量、carry 分析和成本模型
校准，包括主要货币对与交叉盘的价差和市场冲击。

## 数据集

- **来源**：OANDA REST v20 API 的 production endpoint。
- **覆盖区间**：日频数据从 2011-01-01 至今；4 小时频 bar 从 2015 年开始。
- **货币对**：20 个，包括 4 个主要货币对、3 个商品货币对和 13 个交叉盘。
- **磁盘占用**：总计约 22 MB；日频 parquet 约 1.5 MB，4 小时频 parquet 约 8.6 MB，另含按标的进行 Hive 分区的文件。
- **运行时间**：日频刷新约 3-5 分钟；4 小时频刷新约 10-15 分钟。OANDA 限流为每分钟 120 次请求。
- **API key**：需要 `OANDA_API_KEY`，可在 https://developer.oanda.com/ 申请免费 practice account；production credentials 也可使用。
- **许可与署名**：数据可按 OANDA API 条款用于个人和教育用途（https://www.oanda.com/legal/api-terms-of-service）。不得再分发原始时间序列；可以发布收益、特征和模型输出等派生分析。

## 货币对列表

| 分组 | 货币对 |
| --- | --- |
| 主要货币对 | EUR_USD, GBP_USD, USD_JPY, USD_CHF |
| 商品货币对 | AUD_USD, USD_CAD, NZD_USD |
| 交叉盘 | EUR_GBP, EUR_JPY, EUR_CHF, EUR_CAD, EUR_AUD, GBP_JPY, GBP_CHF, GBP_AUD, AUD_JPY, CHF_JPY, CAD_JPY, NZD_JPY, AUD_NZD |

## 下载

```bash
uv run python data/fx/market/download.py              # 完整刷新（日频与 4 小时频）
uv run python data/fx/market/download.py --dry-run    # 仅预览下载计划
```

`$ML4T_DATA_PATH/fx/` 下的输出布局：

```
daily.parquet                 # 汇总日频 bar，frequency="daily" 时的 loader 读取目标
4h.parquet                    # 汇总 4 小时频 bar，frequency="4h" 时的 loader 读取目标
fx_dictionary.parquet         # 货币对元数据：base/quote、group、OANDA instrument code
ohlcv_daily/symbol=<PAIR>/data.parquet     # 按标的进行 Hive 分区的日频 bar，保留 provider 原始格式
ohlcv_4h/symbol=<PAIR>/data.parquet        # 按标的进行 Hive 分区的 4 小时频 bar
config.yaml                   # 货币对列表、日期范围与 API 端点配置
```

根目录下的汇总 parquet 是 `load_fx_pairs()` 的读取对象。按标的进行 Hive 分区的文件
用于增量刷新和单一货币对分析。

## 加载

```python
from data import load_fx_pairs

df = load_fx_pairs()                              # 默认加载 4 小时频 bar
df = load_fx_pairs(frequency="daily")
df = load_fx_pairs(pairs=["EUR_USD", "GBP_USD"])
df = load_fx_pairs(start_date="2020-01-01", end_date="2023-12-31")
```

标准数据结构（Schema）：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `symbol` | String | FX 货币对，例如 `EUR_USD` |
| `timestamp` | Datetime | bar 时间戳（UTC） |
| `open` | Float | 开盘中间价 |
| `high` | Float | 最高价 |
| `low` | Float | 最低价 |
| `close` | Float | 收盘价 |
| `volume` | Int | tick 成交量 |

## 使用方

- **第 2 章**：`12_fx_pairs_eda.py`。
- **第 7 章**：`01_data_quality_diagnostics.py`。
- **第 16 章验证模块**：`validation/weights.py`。
- **第 18 章**：`01_cost_taxonomy.py`、`02_spread_estimation.py`、`03_market_impact_calibration.py`。
- **`case_studies/fx_pairs/`**：从 `01_feasibility_analysis.py` 到 `17_strategy_analysis.py` 的完整研究流程。
