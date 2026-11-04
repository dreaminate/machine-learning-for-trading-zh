<a id="equity-positioning-13f--form-4"></a>

# 股票持仓：13F + Form 4

这些 SEC 监管申报反映股票层面的**机构持仓**和**内部人活动**。SEC EDGAR 数据属于公有
领域。下载时需使用说明身份的 `User-Agent`，并遵守每秒 10 次请求的限制；本仓库脚本
已自动处理。

<a id="datasets"></a>

## 数据集

| 数据集 | 申报表格 | 标的池 | 下载脚本 | 加载函数 |
| --- | --- | --- | --- | --- |
| 机构持仓 | 13F | 10 家精选机构（per-cik）或全标的池（bulk） | `13f_download.py` | `load_institutional_holdings_13f`, `load_13f_stock_features`, `load_13f_edges`, `load_13f_bulk_holdings` |
| 内部人交易 | Form 4 | 用户指定股票代码 | `form4_download.py` | 原始 XML，通过 `pathlib` 直接读取；见第 4 章 NB 03 |

<a id="download-commands"></a>

## 下载命令

```bash
# === 13F 机构持仓 ===

# per-cik（默认）：10 家精选机构，各取最近 4 份 13F-HR 申报
uv run python data/equities/positioning/13f_download.py
uv run python data/equities/positioning/13f_download.py --num-filings 8
uv run python data/equities/positioning/13f_download.py --max-institutions 3

# bulk：一个或多个季度申报窗口，使用 SEC 的季度标签
uv run python data/equities/positioning/13f_download.py --mode bulk --quarters 2024Q3
uv run python data/equities/positioning/13f_download.py --mode bulk --quarters 2024Q2,2024Q3

# === Form 4 内部人交易 ===

uv run python data/equities/positioning/form4_download.py --ticker TSLA --count 20
uv run python data/equities/positioning/form4_download.py --ticker TSLA,AAPL,MSFT --count 10
```

<a id="directory-layout"></a>

## 目录布局

```
$ML4T_DATA_PATH/equities/positioning/
├── 13f/
│   ├── institutional_holdings.parquet       # per-cik：10 家精选机构的原始持仓
│   ├── institution_stock_edges.parquet      # per-cik：机构到股票的图边
│   ├── stock_features.parquet               # per-cik：股票层面特征
│   ├── coownership_matrix.npy               # per-cik：股票间相似度矩阵
│   ├── coownership_stocks.txt               # per-cik：行列对应的 CUSIP
│   └── bulk/
│       └── {YYYYQN}/
│           ├── institutional_holdings.parquet   # bulk：完整窗口标的池，约 300 万行
│           └── bulk_13f.zip                     # 缓存的 SEC 原始 zip
└── form4/
    └── {TICKER}/{accession}.xml             # Form 4 内部人申报原始文件
```

<a id="loading"></a>

## 加载

```python
from data import (
    load_institutional_holdings_13f,
    load_13f_stock_features,
    load_13f_edges,
    load_13f_bulk_holdings,
)

# 13F per-cik 精选机构数据
holdings = load_institutional_holdings_13f(start_date="2024-01-01")
features = load_13f_stock_features()
edges = load_13f_edges()

# 13F bulk：单季度全标的池
q3_2024 = load_13f_bulk_holdings("2024Q3")
```

持仓数据保留 SEC 的两个日期：`report_date` 是季末持仓日期，
`filing_date` 是申报文件公开的日期。

<a id="consumers"></a>

## 使用方

- **第 4 章 NB 03**：解析 Form 4 内部人交易；
- **第 4 章 NB 05**：通过 `--mode bulk` 进行全标的池 13F 分析；
- **第 10 章 NB 02**：从 13F 持仓学习资产嵌入；
- **第 22 章 NB 07**：机构持仓关系图与拥挤度信号；
- **第 23 章**：`09_knowledge_graph_features`、`05_institutional_holdings_kg`、`04_rag_comparison_benchmark`。
