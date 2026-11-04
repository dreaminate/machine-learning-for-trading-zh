<a id="etf-universe-yahoo-finance"></a>

# ETF 标的池（Yahoo Finance）

100 只多元化 ETF，横跨九个主题类别，是第 6 章动量策略和第 11-20 章 ETF 案例研究
使用的主要标的池。日频 OHLCV 可回溯到 2006 年。

<a id="dataset"></a>

## 数据集

- **来源**：Yahoo Finance，通过 `yfinance` Python 包获取。
- **覆盖区间**：2006-01-01 至今，日频 OHLCV。
- **标的**：9 类资产中的 100 只 ETF。
- **磁盘占用**：约 29 MB。
- **运行时间**：完整刷新约 2-3 分钟；yfinance 使用 Yahoo Finance 公共端点，存在轻度限流。
- **API 密钥**：不需要。
- **许可与署名**：Yahoo Finance 数据可免费用于个人和教育用途（https://policies.yahoo.com/us/en/yahoo/terms/index.htm）。不得再分发原始 OHLCV；可以发布收益、特征和模型输出等派生分析。发布结果时应注明 Yahoo Finance 为数据来源。

<a id="categories"></a>

## 类别

| 分组 | 数量 | 标的 |
| --- | --- | --- |
| 美国宽基股票 | 10 | SPY, QQQ, IWM, DIA, VTI, MDY, IJR, RSP, IVW, IVE |
| 美国风格股票 | 10 | VTV, VUG, MTUM, QUAL, VLUE, USMV, DVY, SDY, VIG, SCHD |
| 美国行业 | 13 | XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY, XLRE, VNQ, IYR |
| 发达市场股票 | 18 | EFA, VEA, VGK, IEFA, ACWI, ACWX, EWJ, EWG, EWU, EWT, EWH, EWQ, EWL, EWN, EWI, EWP, EWC, EWA |
| 新兴市场股票 | 11 | EEM, VWO, IEMG, FXI, MCHI, EWZ, EWY, EWW, INDA, EZA, THD |
| 固定收益 | 15 | AGG, BND, BNDX, TLT, IEF, SHY, GOVT, BIL, LQD, VCSH, HYG, JNK, TIP, EMB, MUB |
| 大宗商品 | 9 | GLD, IAU, SLV, PPLT, USO, UNG, DBC, GSG, DBA |
| 主题行业 | 10 | IBB, XBI, SMH, SOXX, KRE, XME, OIH, XRT, ITB, ITA |
| 货币 | 4 | UUP, FXE, FXY, FXB |

完整标的列表和类别标签见 `config.yaml`。

<a id="download"></a>

## 下载

```bash
uv run python data/etfs/market/download.py              # 下载全部 100 只 ETF
uv run python data/etfs/market/download.py --symbol SPY # 下载单个标的
uv run python data/etfs/market/download.py --dry-run    # 仅预览下载计划
```

`$ML4T_DATA_PATH/etfs/market/` 下的输出布局：

```
etf_universe.parquet                    # 100 只 ETF 的汇总日频 OHLCV，加载函数读取目标
ohlcv_1d/ticker=<TICKER>/...            # 按标的进行 Hive 分区的 K 线，保留提供方原始格式
etf_universe_dictionary.parquet         # 标的元数据：symbol、group、description
etf_universe_metadata.json              # 数据集元数据：行数、日期范围
```

<a id="loading"></a>

## 加载

```python
from data import load_etfs

df = load_etfs()                                             # 全部 100 只 ETF
df = load_etfs(symbols=["SPY", "QQQ", "IWM"])
df = load_etfs(start_date="2020-01-01", end_date="2024-12-31")
```

规范数据结构：

| 列名        | 类型     | 说明          |
| ----------- | -------- | ------------- |
| `symbol`    | String   | ETF 代码      |
| `timestamp` | Date     | 交易日期      |
| `open`      | Float    | 开盘价        |
| `high`      | Float    | 最高价        |
| `low`       | Float    | 最低价        |
| `close`     | Float    | 收盘价        |
| `volume`    | Int      | 成交量        |

<a id="consumers"></a>

## 使用方

- **第 2 章**：`01_etf_eda.py`。
- **第 6 章**：`01_etfs_setup.py`（策略定义）。
- **第 8 章**：`01_price_volume_features.py`、`03_structural_cross_instrument_features.py`、`05_feature_selection.py`、`06_robustness_sensitivity.py`、`07_event_studies.py`。
- **第 16 章**：`06_framework_parity.py`、`09_performance_reporting.py`、`11_sharpe_ratio_inference.py`。
- **第 18 章**：`01_cost_taxonomy.py`、`03_market_impact_calibration.py`、`06_ml4t_execution_demo.py`。
- **`case_studies/etfs/`**：从 `01_feasibility_analysis.py` 到
  `20_strategy_analysis.py` 的完整流程，是面向读者的核心案例研究。
