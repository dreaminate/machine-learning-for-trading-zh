<a id="prediction-markets"></a>

# 预测市场

来自 Kalshi（受 CFTC 监管）和 Polymarket（链上市场）的事件结果概率数据。全书将预测市场
视为另类资产类别，与股票、加密资产和期货并列分析。

<a id="datasets"></a>

## 数据集

| 交易场所 | 频率 | 覆盖区间 | 加载函数 |
| --- | --- | --- | --- |
| Kalshi | 日频 OHLCV | 2021 年至今 | `load_kalshi` |
| Polymarket | 日频 OHLCV | 2020 年至今 | `load_polymarket` |

<a id="download"></a>

## 下载

```bash
# 两个平台（约 2 分钟，无需 API 密钥）
uv run python data/prediction_markets/download.py

# 单个平台
uv run python data/prediction_markets/download.py --provider kalshi
uv run python data/prediction_markets/download.py --provider polymarket
```

<a id="coverage-levers"></a>

### 覆盖范围参数

默认值位于 [`config.yaml`](config.yaml)。可在单次运行中覆盖，而无需修改文件：

| 参数 | 适用平台 | 作用 |
| --- | --- | --- |
| `--start-date YYYY-MM-DD` | 两个平台 | 覆盖 `start` 起点 |
| `--end-date YYYY-MM-DD` | 两个平台 | 覆盖 `end` 终点 |
| `--max-markets-per-category N` | Polymarket | 每类保留市场数上限 |
| `--search-results-per-query N` | Polymarket | 应用每类上限前，每次查询检查的搜索结果数 |
| `--categories crypto,economics` | Polymarket | 替换类别列表；每个类别都必须有对应的 `search_terms` 配置 |

```bash
# 扩大时间窗口和搜索深度，并提高每类市场上限
uv run python data/prediction_markets/download.py \
    --provider polymarket \
    --start-date 2025-01-01 --end-date 2026-12-31 \
    --max-markets-per-category 10 \
    --search-results-per-query 25
```

每次运行都会先打印解析后的参数值。`--dry-run` 只列出待下载内容，不访问 API。

<a id="files-produced"></a>

## 生成文件

```
$ML4T_DATA_PATH/prediction_markets/
├── kalshi_events.parquet                  # 事件层面的 OHLCV
├── kalshi_events_profile.json             # 数据结构与汇总统计
├── polymarket_events.parquet
├── polymarket_events_profile.json
└── prediction_markets_metadata.parquet    # 合并后的事件元数据
```

<a id="loading"></a>

## 加载

```python
from data import load_kalshi, load_polymarket

kalshi = load_kalshi(start_date="2025-10-01")
polymarket = load_polymarket(symbols=["WILL-BITCOIN-HIT-150K-BY-JUNE-2026:YES"])
```

两个加载函数都接受 `symbols`、`start_date` 和 `end_date` 筛选参数，并返回标准
`(timestamp, symbol, open, high, low, close, volume)` 数据结构。Polymarket 还提供
`category` 列，记录数据提供方的类别标签。

<a id="consumers"></a>

## 使用方

- 第 2 章：跨资产 EDA，将事件合约作为可交易资产分析；
- 第 6 章：预测市场案例，研究事件结果确定时的类资金费率 alpha。

<a id="license--cost--size"></a>

## 许可、成本与存储

- **Kalshi**：公共 REST 端点；获取历史 K 线不需要 API 密钥。Kalshi 开发者条款允许个人研究用途（https://kalshi.com/developers/terms），发布结果时应注明 Kalshi 为来源。
- **Polymarket**：公共 Gamma/CLOB 端点；获取历史 K 线不需要 API 密钥。Polymarket 服务条款允许只读研究用途（https://polymarket.com/terms-of-service），发布结果时应注明 Polymarket 为来源。
- **磁盘占用**：两个平台总计低于 2 MB，仅含历史 OHLCV，不含订单簿快照。
- **运行时间**：完整刷新约 2 分钟。

<a id="notes"></a>

## 说明

Kalshi 受 CFTC 监管并以现金结算；Polymarket 在链上使用稳定币结算，且限制美国用户访问。
下载脚本不会以交易者身份认证，只读取历史 K 线。
