<a id="macroeconomic-indicators-fred"></a>

# 宏观经济指标（FRED）

约 40 条来自 Federal Reserve Economic Data（FRED）的宏观经济和金融条件时间序列。
全书用其识别市场状态、构造宏观因子，并作为因果分析中的控制变量。全部序列存储在一个
宽表 parquet 中。

<a id="dataset"></a>

## 数据集

- **来源**：Federal Reserve Bank of St. Louis 维护的 FRED，通过公共 REST API 获取。
- **覆盖区间**：2000-01-01 至今；原始数据混合日、周、月频率，加载函数输出统一对齐为日频。
- **序列**：约 40 条，包括美国国债收益率、信用利差、波动率指数、实体经济指标和金融条件指数。
- **磁盘占用**：低于 1 MB，包括主 parquet、元数据和数据字典。
- **运行时间**：完整刷新少于 2 分钟，FRED API 响应很快。
- **API 密钥**：需要 `FRED_API_KEY`，可从 https://fred.stlouisfed.org/docs/api/api_key.html 免费获取。
- **许可与署名**：FRED 数据属于公有领域；重新展示序列时应注明来源。详见 https://fred.stlouisfed.org/legal/。

<a id="key-series"></a>

## 关键序列

| 分组 | 序列 |
| --- | --- |
| 美国国债收益率 | DGS1MO, DGS3MO, DGS6MO, DGS1, DGS2, DGS5, DGS10, DGS30 |
| 利差 | T10Y2Y, T10Y3M, BAMLH0A0HYM2, TEDRATE |
| 波动率 | VIXCLS, MOVE |
| 实体经济 | UNRATE, INDPRO, CPIAUCSL, PCEPI, GDP |
| 金融条件 | NFCI, STLFSI4 |

完整列表和描述见 `config.yaml` 与 `fred_macro_metadata.parquet`（通过 `load_macro_metadata()` 加载）。

<a id="download"></a>

## 下载

```bash
uv run python data/macro/download.py           # 完整刷新
uv run python data/macro/download.py --dry-run # 仅预览下载计划
```

`$ML4T_DATA_PATH/macro/` 下的输出布局：

```
fred_macro.parquet                # 主宽表序列，加载函数读取目标
fred_macro_metadata.parquet       # 各序列元数据：name、group、description、source id
fred_macro_dictionary.parquet     # 序列名称代码表
fred_macro_profile.json           # 汇总统计
fred_macro_raw.parquet            # 未处理的原始下载，留作核对
fred_macro_raw_dictionary.parquet
fred_macro_raw_profile.json
```

<a id="loading"></a>

## 加载

```python
from data import load_macro, load_macro_metadata

df = load_macro()                              # 全部序列，宽表格式
df = load_macro(series=["DGS10", "DGS2", "VIXCLS"])
df = load_macro(start_date="2015-01-01", end_date="2023-12-31")

meta = load_macro_metadata()                   # 序列元数据表
```

加载函数输出的规范数据结构：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `timestamp` | Date | 观测日期 |
| `{SERIES}` | Float | 序列值，每个代码对应一列 |

磁盘上的 parquet 使用 `date`；`load_macro()` 会将其重命名为 `timestamp`，与全书标准字段一致。

<a id="consumers"></a>

## 使用方

- **第 4 章**：`06_fred_macro_eda.py`、`07_macro_data_alignment.py`。
- **第 7 章**：`08_causal_sanity_checks.py`。
- **第 8 章**：`04_fundamentals_macro_calendar.py`。
- **第 16 章**：`01_backtest_first_principles.py`、`06_framework_parity.py`。
- **第 18 章**：`02_spread_estimation.py`、`03_market_impact_calibration.py`。
