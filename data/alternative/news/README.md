<a id="financial-news-archives"></a>

# 金融新闻档案

两个金融新闻语料库，用于情绪分析、文本信号构建和新闻收益实验，均通过 HuggingFace Hub 分发。

| 数据集 | 记录数 | 覆盖区间 | 磁盘占用 | 来源 |
| --- | --- | --- | --- | --- |
| FNSPID | 1,570 万条标题，覆盖 4,775 家 S&P 500 公司 | 1999-2023 | 100 万条样本约 50 MB；完整数据约 3 GB | HuggingFace `Zihan1004/FNSPID` |
| Bloomberg 新闻档案 | 约 47 万条新闻及结构化金融数据 | 2006-2013 | 约 940 MB | HuggingFace 镜像 |

两者都是 HuggingFace 公共数据集：**不需要 API 密钥**，但免费 HuggingFace 账号（`huggingface-cli login`）会让下载更快、更可靠。

## FNSPID

大规模金融新闻数据集，将新闻标题与股票代码对应。第 10 章用其构造新闻情绪特征，
并进行收益归因实验。

- **来源与引用**：Zhao 等，"FNSPID: A Comprehensive Financial News Dataset in Time Series," *arXiv:2402.06698*（2024）。GitHub: https://github.com/Zdong104/FNSPID_Financial_News_Dataset。
- **许可**：HuggingFace 数据集页面标注为 `cc-by-4.0`；引用 FNSPID 论文后可自由使用，包括商业用途。
- **磁盘占用**：默认的 100 万条样本约 50 MB，完整数据约 3 GB。
- **运行时间**：100 万条样本约 30 秒，完整下载约 10 分钟。

<a id="download"></a>

### 下载

```bash
# 100 万条样本（默认、推荐，约 50 MB）
uv run python data/alternative/news/fnspid_download.py

# 更大样本
uv run python data/alternative/news/fnspid_download.py --sample 2000000
uv run python data/alternative/news/fnspid_download.py --sample 0   # 完整数据，约 1,570 万行

# 仅预览下载计划
uv run python data/alternative/news/fnspid_download.py --dry-run
```

`$ML4T_DATA_PATH/alternative/news/fnspid/` 下的输出：

```
fnspid_1000k.parquet      # 100 万条样本（默认）
fnspid_2000k.parquet      # 使用 --sample 2000000 时
fnspid_full.parquet       # --sample 0
```

<a id="loading"></a>

### 加载

```python
from data import load_fnspid

news = load_fnspid()                                               # 磁盘上最新的样本文件
aapl = load_fnspid(symbols=["AAPL", "MSFT"],
                   start_date="2020-01-01", end_date="2023-12-31")
```

数据结构：`symbol`、`timestamp`、`title`、`body`、`source`、`url`。

<a id="consumers"></a>

### 使用方

- **第 10 章**：`07_news_return_signals.py`、`08_text_feature_evaluation.py`。

<a id="bloomberg-news-archive"></a>

## Bloomberg 新闻档案

该档案包含 Bloomberg 新闻标题、正文和结构化金融数据序列，通过 HuggingFace 镜像分发。
它是情绪分析、主题建模与跨数据集稳健性检验使用的第二套语料库。

- **来源**：HuggingFace 上的 Bloomberg 档案镜像。
- **许可**：底层文本归 Bloomberg 所有；镜像档案按 HuggingFace 条款**仅供研究使用**，不得商业再分发。超出个人学习用途前应阅读 HuggingFace 数据集卡片。
- **磁盘占用**：总计约 940 MB，其中新闻约 460 MB，结构化数据约 480 MB。
- **运行时间**：约 3-5 分钟。

<a id="download-1"></a>

### 下载

```bash
uv run python data/alternative/news/bloomberg_download.py
```

`$ML4T_DATA_PATH/alternative/news/bloomberg/` 下的输出：

```
bloomberg_news.parquet                   # 标题与正文语料，约 460 MB
bloomberg_financial_data.parquet.gzip    # 结构化金融字段，约 480 MB
.cache/huggingface/download/             # HuggingFace 下载暂存目录，可清理
```

<a id="loading-1"></a>

### 加载

```python
from data import load_bloomberg_news
df = load_bloomberg_news(start_date="2010-01-01", end_date="2013-12-31")
```

加载函数读取 ``bloomberg_news.parquet``（标题与正文语料库），并以规范字段 ``timestamp``
返回文章发布时间。结构化财务数据文件仍在需要时直接读取。Bloomberg 语料库作为 FNSPID
的补充；构建新处理流程时，优先使用 ``load_fnspid()``。

<a id="consumers-1"></a>

### 使用方

- **第 22 章**：ESG RAG 与微调的比较实验（`06_esg_rag_vs_finetune.py`）。
