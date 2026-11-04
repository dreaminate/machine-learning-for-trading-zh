<a id="us-equities-nasdaq-data-link-wiki-prices"></a>

# 美国股票（NASDAQ Data Link WIKI Prices）

约 3,200 家美国公司的历史 OHLCV，覆盖 1962-01-02 至 2018-03-27。数据包含已退市公司，
可避免因剔除退市样本造成的生存者偏差。NASDAQ Data Link 已于 2018 年 3 月停止更新该
数据集，因此首次下载后无需增量刷新。

<a id="dataset"></a>

## 数据集

- **来源**：NASDAQ Data Link（原 Quandl）`WIKI/PRICES`；
- **覆盖区间**：1962-01-02 至 2018-03-27，日频 OHLCV，约 3,199 个美国股票代码；
- **磁盘占用**：parquet 约 650 MB；
- **访问方式**：免费，但需要 NASDAQ Data Link API 密钥（https://data.nasdaq.com/sign-up）；
- **标准字段**：`symbol`、`timestamp`（Date）、`open`、`high`、`low`、`close`、`volume`、`adj_close` 等。

<a id="download"></a>

## 下载

```bash
# 一次性：几分钟量级，650 MB
uv run python data/equities/market/us_equities/download.py

# 不访问 API，只预览
uv run python data/equities/market/us_equities/download.py --dry-run

# 即使 parquet 已在磁盘上，也重新下载
uv run python data/equities/market/us_equities/download.py --force
```

API 密钥解析顺序（先匹配先使用）：

1. CLI 参数 `--api-key <key>`；
2. 环境变量 `QUANDL_API_KEY`；
3. 环境变量 `NASDAQ_DATA_LINK_API_KEY`；
4. 仓库根目录 `.env` 文件中的同名配置项。

输出：`$ML4T_DATA_PATH/equities/us_equities/us_equities.parquet`。

<a id="loading"></a>

## 加载

```python
from data import load_us_equities

df = load_us_equities()                        # 完整标的池
df = load_us_equities(symbols=["AAPL", "MSFT"])
df = load_us_equities(start_date="2000-01-01", end_date="2010-12-31")
df = load_us_equities(max_symbols=50)          # 随机选取 50 个标的用于原型验证
```

如果 parquet 缺失，加载函数会抛出 `DataNotFoundError`，并给出准确下载命令。

<a id="consumers"></a>

## 使用方

- `case_studies/us_equities_panel/`：第 7-20 章案例研究使用该标的池；
- 第 2 章 EDA notebook `01_us_equities_eda.py`：检查数据覆盖范围；
- 其他需要长期、无生存者偏差美国股票历史的章节。
