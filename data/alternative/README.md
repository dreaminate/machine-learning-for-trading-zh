<a id="alternative-data-cross-asset-third-party"></a>

# 跨资产第三方另类数据

这里的范围已收窄：跨资产、或不绑定单一资产类别的数据集放在这里。SEC 申报文件和 13F 现在位于 `data/equities/{fundamentals,positioning}/`；CFTC 交易者持仓报告（Commitment of Traders）位于 `data/futures/positioning/`；链上数据（DefiLlama、CoinGecko）位于 `data/crypto/onchain/`。

<a id="directory"></a>

## 目录

| 子目录 | 数据集 | 下载脚本 | 加载函数 |
| --- | --- | --- | --- |
| `news/` | Bloomberg 新闻档案与 FNSPID 金融新闻标题 | `news/bloomberg_download.py`, `news/fnspid_download.py` | `load_bloomberg_news`, `load_fnspid` |
| `text/` | 参考与基准语料库（Financial Phrasebank） | -（使用 HuggingFace 缓存） | `load_financial_phrasebank` |

所有加载函数都返回 Polars DataFrame。每个子目录都有自己的 README，包含下载说明和存储占用。

<a id="quick-start"></a>

## 快速开始

```bash
# FNSPID 新闻（HuggingFace，约 1 GB）
uv run python data/alternative/news/fnspid_download.py

# Bloomberg 新闻档案（HuggingFace 镜像）
uv run python data/alternative/news/bloomberg_download.py
```

<a id="from-python"></a>

## Python 使用

```python
from data import load_bloomberg_news, load_financial_phrasebank, load_fnspid

news = load_fnspid(symbols=["AAPL", "MSFT"], start_date="2020-01-01")
phrasebook = load_financial_phrasebank(agreement="100")
```

缺少数据时，加载函数会抛出 `DataNotFoundError`，指向相关子目录 README 和准确下载命令。
