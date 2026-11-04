<a id="fx-pairs-oanda"></a>

# 外汇货币对（OANDA）

20 个主要外汇货币对，提供日频和 4 小时 K 线。用于货币动量、套息分析和成本模型
校准，包括主要货币对与交叉盘的价差和市场冲击比较。

<a id="dataset"></a>

## 数据集

- **来源**：OANDA REST v20 API 的生产环境端点。
- **覆盖区间**：日频数据回填至 2011-01-01；4 小时 K 线从 2015 年开始。
- **货币对**：20 个，包括 4 个主要货币对、3 个商品货币对和 13 个交叉盘。
- **磁盘占用**：总计约 22 MB；日频 parquet 约 1.5 MB，4 小时频 parquet 约 8.6 MB，另含按标的进行 Hive 分区的文件。
- **运行时间**：日频刷新约 3-5 分钟；4 小时频刷新约 10-15 分钟。OANDA 限流为每分钟 120 次请求。
- **API 密钥**：需要 `OANDA_API_KEY`，可在 https://developer.oanda.com/ 申请免费模拟账户；生产环境凭据也可使用。
- **许可与署名**：数据可按 OANDA API 条款用于个人和教育用途（https://www.oanda.com/legal/api-terms-of-service）。不得再分发原始时间序列；可以发布收益、特征和模型输出等派生分析。

<a id="pairs"></a>

## 货币对列表

| 分组 | 货币对 |
| --- | --- |
| 主要货币对 | EUR_USD, GBP_USD, USD_JPY, USD_CHF |
| 商品货币对 | AUD_USD, USD_CAD, NZD_USD |
| 交叉盘 | EUR_GBP, EUR_JPY, EUR_CHF, EUR_CAD, EUR_AUD, GBP_JPY, GBP_CHF, GBP_AUD, AUD_JPY, CHF_JPY, CAD_JPY, NZD_JPY, AUD_NZD |

<a id="download"></a>

## 下载

```bash
uv run python data/fx/market/download.py              # 完整刷新（日频与 4 小时频）
uv run python data/fx/market/download.py --dry-run    # 仅预览下载计划
```

`$ML4T_DATA_PATH/fx/` 下的输出布局：

```
daily.parquet                 # 汇总日频 K 线，frequency="daily" 时的加载函数读取目标
4h.parquet                    # 汇总 4 小时 K 线，frequency="4h" 时的加载函数读取目标
fx_dictionary.parquet         # 货币对元数据：基础/报价货币、分组、OANDA 品种代码
ohlcv_daily/symbol=<PAIR>/data.parquet     # 按标的进行 Hive 分区的日频 K 线，保留提供方原始格式
ohlcv_4h/symbol=<PAIR>/data.parquet        # 按标的进行 Hive 分区的 4 小时 K 线
config.yaml                   # 货币对列表、日期范围与 API 端点配置
```

根目录下的汇总 parquet 是 `load_fx_pairs()` 的读取对象。按标的进行 Hive 分区的文件
用于增量刷新和单一货币对分析。

<a id="loading"></a>

## 加载

```python
from data import load_fx_pairs

df = load_fx_pairs()                              # 默认加载 4 小时 K 线
df = load_fx_pairs(frequency="daily")
df = load_fx_pairs(pairs=["EUR_USD", "GBP_USD"])
df = load_fx_pairs(start_date="2020-01-01", end_date="2023-12-31")
```

规范数据结构：

| 列名        | 类型     | 说明                        |
| ----------- | -------- | --------------------------- |
| `symbol`    | String   | 外汇货币对（例如 `EUR_USD`） |
| `timestamp` | Datetime | K 线时间戳（UTC）           |
| `open`      | Float    | 开盘价（买卖中间价）        |
| `high`      | Float    | 最高价                      |
| `low`       | Float    | 最低价                      |
| `close`     | Float    | 收盘价                      |
| `volume`    | Int      | Tick volume                 |

<a id="consumers"></a>

## 使用方

- **第 2 章**：`12_fx_pairs_eda.py`。
- **第 7 章**：`01_data_quality_diagnostics.py`。
- **第 16 章验证**：`validation/weights.py`。
- **第 18 章**：`01_cost_taxonomy.py`、`02_spread_estimation.py`、`03_market_impact_calibration.py`。
- **`case_studies/fx_pairs/`**：从 `01_feasibility_analysis.py` 到
  `19_strategy_analysis.py` 的完整流程。
