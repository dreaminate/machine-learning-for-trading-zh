<a id="text-reference-corpora"></a>

# 文本参考语料库

这些有标签文本语料库用于 NLP 模型训练或评估。不同于 `sec/`（本仓库生成的申报文件）或 `news/`（镜像新闻档案），这里是已发表的学术数据集。

<a id="datasets"></a>

## 数据集

| 语料库 | 大小 | 用途 | 加载函数 |
| --- | --- | --- | --- |
| Financial Phrasebank（Malo 等，2014） | 约 2,300-4,800 个句子，取决于标注一致性阈值 | 情绪分类基准 | `load_financial_phrasebank` |

<a id="on-disk-layout"></a>

## 磁盘布局

```
$ML4T_DATA_PATH/alternative/text/financial_phrasebank/
├── sentences_allagree.parquet    # 100% 一致，约 2,264 行（默认）
├── sentences_75agree.parquet     # 约 3,453 行
├── sentences_66agree.parquet     # 约 4,217 行
└── sentences_50agree.parquet     # 约 4,846 行
```

总磁盘占用低于 500 KB。首次加载会触发一次 HuggingFace 下载（约 1-2 秒）。

## Financial Phrasebank

这是金融情绪分析的学术基准。语料来自金融新闻，人工标注为 positive、neutral
或 negative。数据提供 100%、75%、66%、50% 四档标注一致性阈值；`allagree` 子集最可靠，
但样本量最小。

**许可**：Creative Commons Attribution-NonCommercial-ShareAlike 3.0（`CC BY-NC-SA 3.0`）。
可免费用于学术和非商业研究，使用时需引用 Malo 等（2014）。

<a id="download"></a>

### 下载

```bash
# 加载函数首次调用时会从 HuggingFace 下载；无需手动步骤。
uv run python -c "from data import load_financial_phrasebank; df = load_financial_phrasebank(); print(df.shape)"
```

手动预填充缓存：

```python
from huggingface_hub import hf_hub_download
import zipfile, polars as pl
from pathlib import Path

DATA = Path("$ML4T_DATA_PATH/alternative/text/financial_phrasebank")
zip_path = hf_hub_download("takala/financial_phrasebank",
                           "data/FinancialPhraseBank-v1.0.zip", repo_type="dataset")
label_map = {"negative": 0, "neutral": 1, "positive": 2}
rows = []
with zipfile.ZipFile(zip_path) as z, z.open(
    "FinancialPhraseBank-v1.0/Sentences_AllAgree.txt"
) as f:
    for line in f.read().decode("latin-1").strip().splitlines():
        sentence, label = line.rsplit("@", 1)
        rows.append({"sentence": sentence.strip(), "label": label_map[label.strip()]})
DATA.mkdir(parents=True, exist_ok=True)
pl.DataFrame(rows).write_parquet(DATA / "sentences_allagree.parquet")
```

<a id="loading"></a>

### 加载

```python
from data import load_financial_phrasebank

# 默认使用 100% 一致子集，最可靠，约 2,264 个句子
df = load_financial_phrasebank(agreement="100")

# 也可降低一致性阈值，以获得更多训练数据
df = load_financial_phrasebank(agreement="50")
```

**参考文献**：Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* Journal of the Association for Information Science and Technology, 65(4).

<a id="consumers"></a>

## 使用方

- 第 10 章 NB 01：word2vec 训练；
- 第 10 章 NB 03：情绪随时间变化；
- 第 10 章 NB 04：Transformer 微调。
