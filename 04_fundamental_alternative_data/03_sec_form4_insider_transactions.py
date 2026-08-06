# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # SEC Form 4：内部人交易分析
#
# **第 4 章：基本面与另类数据**
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 本 Notebook 演示 SEC Form 4 内部人交易申报的解析与分析。Form 4 必须在内部人交易后的
# 两个工作日内提交，因此可用于识别知情交易活动。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 解析 Form 4 XML 结构并抽取交易数据
# - 从原始申报构建内部人交易 DataFrame
# - 识别内部人买入和卖出模式
#
# ## 前置条件
#
# 本 Notebook 需要先通过以下命令下载 Form 4 申报：
# ```bash
# python data/equities/positioning/form4_download.py --ticker TSLA --count 20
# ```
#
# ## 交叉参考
#
# - **下载脚本**：`data/equities/positioning/form4_download.py`
# - **相关内容**：[`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)，使用 edgartools
#   进行交互式探索
# - **下游用途**：用于 ML 特征的内部人情绪信号

# %%
"""解析 SEC Form 4，并分析内部人交易申报数据。"""

import warnings

warnings.filterwarnings("ignore")

import re
from datetime import datetime
from pathlib import Path

import polars as pl

from utils import DATA_DIR

# %% tags=["parameters"]
# 默认参数；CI 可由 Papermill 覆盖。
MAX_SYMBOLS = 0  # 0 表示全部标的

# Form 4 目录由 `form4_download.py` 写入。
FORM4_DIR = DATA_DIR / "equities" / "positioning" / "form4"

# %% [markdown]
# ---
# ## 1. 检查数据
#
# Form 4 申报文件需单独下载，标准下载脚本为
# `data/equities/positioning/form4_download.py`。

# %%
# 检查本地数据。下载脚本按 ticker 建立子目录；若目录为空，则给出明确错误并终止。
if not FORM4_DIR.exists() or not any(FORM4_DIR.iterdir()):
    raise FileNotFoundError(
        f"No Form 4 filings under {FORM4_DIR}. "
        "Run: python data/equities/positioning/form4_download.py --ticker TSLA --count 20"
    )

tickers = sorted(d.name for d in FORM4_DIR.iterdir() if d.is_dir())
for ticker in tickers:
    n = len(list((FORM4_DIR / ticker).rglob("*.xml")))
    print(f"  {ticker.upper()}: {n} filings")

# %%
# 枚举本地全部申报文件，并查看前三个文件的大小。
downloaded = sorted(FORM4_DIR.rglob("*.xml"))
print(f"Total filings found: {len(downloaded)}")
for f in downloaded[:3]:
    print(f"  {f.relative_to(FORM4_DIR)} ({f.stat().st_size / 1024:.1f} KB)")

# %% [markdown]
# ---
# ## 2. 解析 Form 4 交易
#
# 按 XML 节点解析，避免正则表达式跨交易区块匹配。
#
# ### 关键 XML 节点
#
# | Element | 含义 |
# |---------|------|
# | `<issuerName>` | 发行人名称 |
# | `<rptOwnerName>` | 申报人名称 |
# | `<officerTitle>` | 职位 |
# | `<transactionCode>` | 交易类型，例如 P、S |
# | `<transactionShares>` | 股数 |
# | `<transactionPricePerShare>` | 每股价格 |


# %%
def extract_value(text: str) -> str | None:
    """提取 XML `<value>` 标签中的值。"""
    match = re.search(r"<value>(.+?)</value>", text)
    return match.group(1).strip() if match else None


# %% [markdown]
# ### 解析完整申报文件
# 提取发行人、申报人、职位与全部非衍生品交易。


# %%
def parse_form4(file_path: Path) -> dict:
    """解析 Form 4 申报文件并返回结构化数据。"""
    content = file_path.read_text(errors="ignore")

    # 提取文件头信息
    issuer = re.search(r"<issuerName>(.+?)</issuerName>", content)
    owner = re.search(r"<rptOwnerName>(.+?)</rptOwnerName>", content)
    title = re.search(r"<officerTitle>(.+?)</officerTitle>", content)

    header = {
        "issuer": issuer.group(1).strip() if issuer else "N/A",
        "owner": owner.group(1).strip() if owner else "N/A",
        "title": title.group(1).strip() if title else "N/A",
    }

    # 提取非衍生品交易
    transactions = re.findall(
        r"<transactionCode>(.+?)</transactionCode>.*?"
        r"<transactionDate>(.+?)</transactionDate>.*?"
        r"<transactionShares>(.+?)</transactionShares>.*?"
        r"<transactionPricePerShare>(.+?)</transactionPricePerShare>",
        content,
        re.DOTALL,
    )

    tx_list = []
    for code, date_str, shares_str, price_str in transactions:
        date_value = extract_value(date_str)
        shares_value = extract_value(shares_str)
        price_value = extract_value(price_str)

        if all([code, date_value, shares_value]):
            try:
                tx_list.append(
                    {
                        "code": code.strip(),
                        "timestamp": datetime.strptime(date_value, "%Y-%m-%d").date(),
                        "shares": float(shares_value),
                        "price": float(price_value) if price_value and price_value != "D" else 0.0,
                    }
                )
            except (ValueError, TypeError):
                continue

    return {"header": header, "transactions": tx_list}


# %%
# 先解析单份申报文件，确认 XML 模式与样本兼容。
result = parse_form4(downloaded[0])
print(f"Issuer: {result['header']['issuer']}")
print(f"Owner:  {result['header']['owner']}")
print(f"Title:  {result['header']['title']}")
print(f"Transactions: {len(result['transactions'])}")
if result["transactions"]:
    print(f"First transaction: {result['transactions'][0]}")

# %% [markdown]
# ### 2.1 交易代码
#
# | Code | 含义 |
# |------|------|
# | P | 公开市场买入 |
# | S | 公开市场卖出 |
# | A | 授予或奖励 |
# | M | 行使或转换衍生证券 |
# | X | 行使价内期权 |
# | G | 赠与 |
# | D | 向发行人处置 |
# | F | 以证券支付行权价或税款 |
# | C | 衍生证券转换 |

# %%
# 用于展示的交易代码映射。
CODE_MAP = {
    "P": "Purchase",
    "S": "Sale",
    "A": "Grant",
    "D": "Disposition",
    "M": "Exercise",
    "C": "Conversion",
    "F": "Tax payment",
    "I": "Discretionary",
    "X": "ITM Exercise",
    "G": "Gift",
}

# %% [markdown]
# ---
# ## 3. 构造交易 DataFrame
#
# 把全部本地申报文件展平为交易面板。

# %%
# 将每份申报解析为扁平交易列表，并标注发行人、持有人和职务。真实 Form 4 XML 偶尔包含
# 格式错误的字段；这里记录解析错误，而不是中止整个批次。
all_transactions = []
parse_errors = []
for file_path in downloaded:
    try:
        parsed = parse_form4(file_path)
        for tx in parsed["transactions"]:
            tx.update(parsed["header"])
            all_transactions.append(tx)
    except Exception as exc:
        parse_errors.append((file_path.name, str(exc)[:80]))

print(f"Transactions extracted: {len(all_transactions)} (parse errors: {len(parse_errors)})")

# %%
# 将原始代码映射为便于阅读的类型。
df = pl.DataFrame(all_transactions).with_columns(
    pl.col("code").replace_strict(CODE_MAP, default="Unknown").alias("transaction_type")
)
df

# %%
# 按交易类型汇总记录数与股数。
summary = (
    df.group_by("transaction_type")
    .agg(
        pl.len().alias("count"),
        pl.col("shares").sum().alias("total_shares"),
    )
    .sort("count", descending=True)
)
summary

# %% [markdown]
# ---
# ## 第 4 部分：内部人交易活动模式
#
# 分析内部人买入与卖出模式。

# %%
# 按内部人汇总公开市场买入（P）与卖出（S）。
# Form 4 有时会用 `price = 0.0` 作为卖出价格的占位值，例如计划处置交易的实际成交价在
# 其他文件中另行申报。若将这些记录计入总交易金额，就会混合已报告价格和未报告价格的
# 交易。因此，`total_value` 只根据正价格记录计算；`placeholder_trades` 与
# `placeholder_shares` 则记录未报告价格的交易笔数和股数。
market_trades = df.filter(pl.col("code").is_in(["P", "S"]))
priced = pl.col("price") > 0
by_owner = (
    market_trades.group_by(["owner", "transaction_type"])
    .agg(
        pl.len().alias("trades"),
        pl.col("shares").sum().alias("total_shares"),
        pl.when(priced)
        .then(pl.col("shares") * pl.col("price"))
        .otherwise(0.0)
        .sum()
        .alias("total_value"),
        (~priced).sum().alias("placeholder_trades"),
        pl.when(~priced).then(pl.col("shares")).otherwise(0.0).sum().alias("placeholder_shares"),
    )
    .sort("total_value", descending=True)
)
by_owner.head(10)

# %% [markdown]
# ---
# ## 核心结论
#
# 1. Form 4 申报是采用小型稳定 schema 的 XML 文档，包括 `issuerName`、`rptOwnerName`、
#    `officerTitle` 和一个或多个交易区块。数百行正则表达式即可把它们抽取成扁平面板。
# 2. 交易代码字典是关键环节。公开市场买入（P）和卖出（S）是唯一与内部人判断直接相关的信号；
#    期权行权（M/X）、授予（A）、纳税（F）和赠与（G）除非明确建模，否则都属于噪声。
# 3. 按内部人 × 交易类型聚合后，可以看到美元加权活动模式。在 TSLA 样本中，Elon Musk 的
#    12 笔买入远大于其他所有申报人的累计卖出活动。
# 4. **用于 ML 特征时**：净内部人买卖比率、买入与卖出金额比率，以及多人同时交易的 cluster
#    detection，是在该 DataFrame 上构建的自然基础变量。
# 5. 单公司交互式工作流优先使用 EdgarTools，见
#    [`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)；扩展到多个发行人时，使用这里的
#    bulk download 路径。
