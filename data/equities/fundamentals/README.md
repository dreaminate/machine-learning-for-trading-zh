<a id="equity-fundamentals-sec-filings--xbrl"></a>

# 股票基本面：SEC 申报与 XBRL

数据来自 SEC EDGAR，包括 10-K、10-Q、8-K 申报文本和 XBRL 财务事实。根据
17 C.F.R. § 203.30-1，这些数据属于公有领域。SEC 要求下载程序使用说明身份的
`User-Agent`，并遵守每秒 10 次请求的限制；本仓库的下载脚本已内置相应控制。

13F 机构持仓和 Form 4 内部人交易位于 `../positioning/`。两者反映持仓与内部人活动，
不属于公司基本面，因此单独存放。

<a id="license--cost"></a>

## 许可与成本

- **许可**：数据属于公有领域，可再分发；使用时应注明 SEC EDGAR 为来源（https://www.sec.gov/os/accessing-edgar-data）。
- **磁盘占用**：完整下载约 240 MB，其中 SP500 10-Q MD&A 约 190 MB、SP100 10-K 全文约 40 MB、每只股票的 8-K 约 1-5 MB、XBRL 基本面约 5 MB。
- **运行时间**：主要受 SEC 每秒 10 次请求的限制。下载 2017-2021 年 SP500 10-Q MD&A 约需 4-5 小时。

<a id="datasets"></a>

## 数据集

| 表格 | 标的池 | 下载脚本 | 加载函数 |
| --- | --- | --- | --- |
| 10-K（年报） | S&P 100 | `filings_download.py --form 10-K --universe sp100` | `load_sec_filings(form_type="10-K")`, `resolve_sec_filings_dir` |
| 10-Q（季度 MD&A） | S&P 500 | `filings_download.py --form 10-Q --universe sp500` | `load_sp500_10q_mda`, `load_sec_filings(form_type="10-Q", universe="sp500")` |
| 8-K（事件申报） | S&P 100 | `filings_download.py --form 8-K --universe sp100` | `load_sec_filings(form_type="8-K")` |
| XBRL 基本面 | 默认 20 只美国大盘股 | `xbrl_download.py` | `load_sec_xbrl_fundamentals` |

<a id="download-commands"></a>

## 下载命令

```bash
# S&P 500 10-Q MD&A（约 4-5 小时，受限流影响；写入约 190 MB parquet）
uv run python data/equities/fundamentals/filings_download.py --form 10-Q --universe sp500 --years 2017-2021

# S&P 100 10-K 全文（2020-2025 年约需 1 小时；写入约 40 MB）
uv run python data/equities/fundamentals/filings_download.py --form 10-K --universe sp100 --years 2020-2025

# S&P 100 8-K 事件申报，下载量较小
uv run python data/equities/fundamentals/filings_download.py --form 8-K --universe sp100 --years 2024-2025

# 冒烟测试
uv run python data/equities/fundamentals/filings_download.py --form 10-Q --universe sp500 --sample 20
uv run python data/equities/fundamentals/filings_download.py --form 10-K --universe sp100 --sample 5

# XBRL 基本面（20 个大盘股 CIK × 2022-2024 年，约 2-3 分钟）
uv run python data/equities/fundamentals/xbrl_download.py
uv run python data/equities/fundamentals/xbrl_download.py --years 2020,2021,2022,2023,2024 \
    --concepts Assets,Revenues,NetIncomeLoss
uv run python data/equities/fundamentals/xbrl_download.py --ciks 320193
```

`filings_download.py` 支持 `--resume`，可恢复中断运行。

<a id="directory-layout"></a>

## 目录布局

目录按申报表格组织，每个数据集位于 `fundamentals/{form}/` 下。

```
$ML4T_DATA_PATH/equities/fundamentals/
├── 10k/
│   └── sp100/
│       ├── {TICKER}/{YEAR}.parquet          # 单份申报文本
│       └── reference/
│           └── all_10k_filings.parquet      # 汇总文件，便于批量加载
├── 10q/
│   └── sp500/
│       └── mda.parquet                      # 全部股票的 10-Q MD&A 汇总文件
├── 8k/
│   └── sp100/
│       ├── {TICKER}/{YEAR}.parquet
│       └── reference/
│           └── all_8k_filings.parquet
└── xbrl/
    ├── fundamentals.parquet                 # CIK × 季度 × 概念面板
    └── filing_dates/CIK{cik}.parquet        # 每个 CIK 的 accession 到 filing_date 缓存
```

<a id="loading"></a>

## 加载

```python
from data import (
    load_sec_filings,
    load_sp500_10q_mda,
    load_sec_xbrl_fundamentals,
)

# S&P 100 的 10-K 全文汇总数据
tenk = load_sec_filings(form_type="10-K", universe="sp100",
                        symbols=["AAPL", "MSFT"], start_date="2022-01-01")

# S&P 500 的 10-Q MD&A
mda = load_sp500_10q_mda(symbols=["AAPL"], start_date="2020-01-01")

# XBRL 基本面面板；PIT 回测应使用 announcement_date
fundamentals = load_sec_xbrl_fundamentals(
    symbols=["AAPL", "MSFT"], years=[2023, 2024],
    concepts=["Assets", "Revenues"],
)
```

如果所需文件缺失，加载函数会抛出 `DataNotFoundError`，并给出对应的下载命令。

<a id="consumers"></a>

## 使用方

- **第 4 章 NB 02**：SEC 申报探索，包括 10-K 文本；
- **第 4 章 NB 04**：XBRL 基本面与双时点（PIT）查询；
- **第 8 章 NB 04**：基本面与宏观横截面特征；
- **第 10 章 NB 09**：来自 10-Q MD&A 的申报文本信号；
- **第 22 章 NB 01-05、08**：基于 SP100 10-K 的 RAG 流程；
- **第 23 章**：8-K 抽取、供应链知识图谱与相关 RAG 基准。
