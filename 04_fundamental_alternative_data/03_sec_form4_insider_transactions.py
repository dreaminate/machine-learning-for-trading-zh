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
# <a id="sec-form-4-insider-transaction-analysis"></a>
#
# # SEC Form 4：内部人交易分析
#
# **第 4 章：基本面与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.1 节（时点数据管线）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 公司高管、董事或持股 10% 以上的股东交易公司股票时，需要提交 Form 4，并须在交易后两个工作日内完成申报。由于时限
# 较短，文件公开时相关信息仍较新，这也使解析 Form 4 有实际价值。上一份 Notebook 通过已解析 Form 4 的库读取数据；本
# Notebook 直接处理 SEC 发布的 XML，因为基于内部人活动构造的特征是否可信，取决于解析器是否可靠，而各种失效情况都
# 出在解析过程。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 读取 Form 4 XML 文件，并指出其中记录发行人、申报内部人和每笔交易的元素；
# - 按每笔交易提取一行，包含交易代码、日期、股数、价格和方向，并保持每个字段与其所属交易对应；
# - 将提取出的行与原始文件中的交易核对，并说明每笔未保留记录的处理原因；
# - 根据交易代码，区分体现买卖决策的交易与占交易量大部分的薪酬事件；
# - 按内部人汇总有价格记录的交易金额，确保无价格记录的行不会被悄悄计入。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# 本 Notebook 读取由以下命令下载的 Form 4 申报文件：
# ```bash
# uv run python data/equities/positioning/form4_download.py --ticker TSLA --count 20
# ```
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **下载脚本**：`data/equities/positioning/form4_download.py`
# - **相关内容**：[`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)（使用 EdgarTools 进行交互式探索）

# %%
"""SEC Form 4 内部人交易分析：解析并分析内部人交易申报文件。"""

import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils import DATA_DIR
from utils.style import (  # 导入 utils.style 会启用 ML4T Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
# 每个股票代码对应一个子目录，由 data/equities/positioning/form4_download.py 写入。
FORM4_DIR = DATA_DIR / "equities" / "positioning" / "form4"

# %% [markdown]
# ---
# <a id="part-1-what-is-on-disk"></a>
#
# ## 第 1 部分：下载到本地的文件
#
# 下载脚本会按发行人的股票代码创建目录，每份申报保存为一个 XML 文件。先查看文件数量和大小是值得的：Form 4 文档很小，
# 只有几百字节的文件通常是错误页面，而不是申报文件。

# %%
if not FORM4_DIR.exists() or not any(FORM4_DIR.iterdir()):
    raise FileNotFoundError(
        f"No Form 4 filings under {FORM4_DIR}. "
        "Run: uv run python data/equities/positioning/form4_download.py --ticker TSLA --count 20"
    )

tickers = sorted(d.name for d in FORM4_DIR.iterdir() if d.is_dir())
downloaded = sorted(f for t in tickers for f in (FORM4_DIR / t).rglob("*.xml"))

for ticker in tickers:
    files = list((FORM4_DIR / ticker).rglob("*.xml"))
    if not files:
        # 下载器会在获取文件前创建目录，因此目录为空表示没有找到申报文件或下载失败。明确报告这一情况，不要对空列表读取文件大小。
        print(f"{ticker.upper()}: no filings downloaded")
        continue
    sizes = sorted(f.stat().st_size / 1024 for f in files)
    print(f"{ticker.upper()}: {len(files)} filings, {sizes[0]:.1f}-{sizes[-1]:.1f} KB each")

if not downloaded:
    raise FileNotFoundError(
        f"Ticker directories exist under {FORM4_DIR} but hold no XML filings. "
        "Re-run data/equities/positioning/form4_download.py."
    )

# %% [markdown]
# ---
# <a id="part-2-reading-the-xml"></a>
#
# ## 第 2 部分：读取 XML
#
# 每份申报中，普通股交易位于 `<nonDerivativeTable>`，期权和其他衍生品交易位于 `<derivativeTable>`；每张表都为每笔交易
# 保存一个交易区块。正因如此，必须使用 XML 解析器，而不能对文档文本直接使用正则表达式：正则表达式无法识别区块边界，
# 可能把一笔交易的交易代码与下一笔交易的价格配对，甚至跨越普通股和期权表的边界。遍历 XML 树可以确保每个字段都对应
# 自己所属的交易。
#
# <a id="the-elements-this-notebook-reads"></a>
#
# ### 本 Notebook 读取的元素
#
# | 元素 | 说明 |
# |---------|-------------|
# | `<issuerName>` | 股票发行公司名称 |
# | `<reportingOwner>` | 每位申报内部人对应一个区块 |
# | `<rptOwnerName>` | 内部人姓名 |
# | `<officerTitle>` | 内部人担任的职位（如有） |
# | `<nonDerivativeTransaction>` | 一笔普通股交易 |
# | `<transactionCode>` | 交易类型 |
# | `<transactionShares>` | 股数 |
# | `<transactionPricePerShare>` | 每股价格；某些交易类型不提供 |
# | `<transactionAcquiredDisposedCode>` | A 表示取得，D 表示处置 |
#
# 下方会单独读取衍生品交易并计数，以便将本 Notebook 保留的行与文件中的全部记录进行核对。


# %%
def find_text(element: ET.Element, path: str) -> str | None:
    """返回 `element` 中 `path` 对应节点去除首尾空白后的文本；节点不存在或文本为空时返回 None。"""
    found = element.find(path)
    if found is None or found.text is None:
        return None
    return found.text.strip() or None


# %% [markdown]
# <a id="one-filing-one-function"></a>
#
# ### 一份申报对应一个解析函数
#
# 一份 Form 4 可能由多位内部人联合提交，此时文档中会有多个 `<reportingOwner>` 区块，并报告所有人的交易。若读取文档中
# 首次出现的姓名，联合申报中的交易就会被错误地归给排在首位的内部人，因此这里将所有申报人作为列表收集，并在每行记录
# 人数。
#
# 以下两类交易不会返回：一类是不同金融工具的衍生品交易；另一类是缺少交易代码、日期或股数，因而无法解释的交易区块。
# 两类记录都会计数，而不是静默丢弃，以便在第 3 部分核对时纳入统计。


# %%
def parse_form4(file_path: Path) -> dict:
    """解析单份申报，返回抬头信息、普通股交易以及未纳入的记录。"""
    root = ET.parse(file_path).getroot()

    owners = [find_text(block, ".//rptOwnerName") for block in root.findall(".//reportingOwner")]
    owners = [name for name in owners if name]
    header = {
        "issuer": find_text(root, ".//issuerName"),
        "owner": "; ".join(owners) if owners else None,
        "n_owners": len(owners),
        "title": find_text(root, ".//officerTitle"),
    }

    trades, incomplete = [], 0
    for tx in root.findall(".//nonDerivativeTransaction"):
        code = find_text(tx, "transactionCoding/transactionCode")
        traded_on = find_text(tx, "transactionDate/value")
        shares = find_text(tx, "transactionAmounts/transactionShares/value")
        price = find_text(tx, "transactionAmounts/transactionPricePerShare/value")
        direction = find_text(tx, "transactionAmounts/transactionAcquiredDisposedCode/value")

        if not (code and traded_on and shares):
            incomplete += 1
            continue
        try:
            trades.append(
                {
                    "code": code,
                    "timestamp": datetime.strptime(traded_on, "%Y-%m-%d").date(),
                    "shares": float(shares),
                    # 授予、赠与和转让给发行人的交易都不会申报价格。
                    # 使用 None 可确保这些记录不会计入任何金额合计；
                    # 若用零替代，乘积会因变成零而悄悄低估总额。
                    "price": float(price) if price else None,
                    "direction": direction,
                }
            )
        except ValueError:
            incomplete += 1

    return {
        "header": header,
        "trades": trades,
        "n_derivative": len(root.findall(".//derivativeTransaction")),
        "n_incomplete": incomplete,
    }


# %% [markdown]
# 先对一份申报运行解析器，是检查元素路径是否正确的低成本方法：路径错误时会返回 `None`，而不是抛出异常，因此“什么都没
# 读到”的解析器看起来会和“成功读取一份空申报”的解析器完全一样。

# %%
sample = parse_form4(downloaded[0])
print(f"Issuer: {sample['header']['issuer']}")
print(f"Reporting owners: {sample['header']['owner']} ({sample['header']['n_owners']})")
print(f"Title: {sample['header']['title']}")
print(f"Common-stock trades: {len(sample['trades'])}")
print(f"Derivative transactions in the same filing: {sample['n_derivative']}")
if sample["trades"]:
    print(f"First trade: {sample['trades'][0]}")

# %% [markdown]
# <a id="what-the-transaction-codes-mean"></a>
#
# ### 交易代码的含义
#
# 交易代码决定一行记录是否包含信息。公开市场买入或卖出是内部人使用自有资金作出的决策；股份授予、期权行权、为缴税而
# 扣留股份或赠与，则是按数月前确定的时间表运行的薪酬安排，并不能说明内部人如何评价该股票。
#
# | 代码 | 说明 |
# |------|-------------|
# | P | 公开市场买入 |
# | S | 公开市场卖出 |
# | A | 授予或奖励 |
# | M | 行使衍生证券 |
# | X | 行使价内期权 |
# | G | 赠与 |
# | D | 转让给发行人 |
# | F | 扣留股份用于缴税 |
# | C | 转换衍生证券 |
# | I | 自主决定的交易 |

# %%
CODE_MAP = {
    "P": "Purchase",
    "S": "Sale",
    "A": "Grant",
    "D": "Disposition to issuer",
    "M": "Derivative exercise",
    "C": "Conversion",
    "F": "Tax withholding",
    "I": "Discretionary",
    "X": "Option exercise",
    "G": "Gift",
}
# 只有这两个代码表示按市场价格买入或卖出的决策。
DECISION_CODES = ["P", "S"]

# %% [markdown]
# ---
# <a id="part-3-every-filing-and-an-account-of-every-trade"></a>
#
# ## 第 3 部分：逐份申报解析并核算每笔交易
#
# 解析全部文件后，每笔普通股交易应对应一行。比行数更重要的是能够解释行数：若解析器悄悄丢掉十分之一的输入，生成的面板
# 看似完整，实际却并非如此。

# %%
rows, per_file = [], []
for file_path in downloaded:
    parsed = parse_form4(file_path)
    for trade in parsed["trades"]:
        rows.append({**trade, **parsed["header"]})
    per_file.append(
        {
            "file": file_path.name,
            "n_owners": parsed["header"]["n_owners"],
            "n_trades": len(parsed["trades"]),
            "n_derivative": parsed["n_derivative"],
            "n_incomplete": parsed["n_incomplete"],
        }
    )

# 为每列显式声明类型。Polars 会根据先读到的行推断 dtype；如果开头几份申报全是赠与，`price` 就会被推断为 null，
# 遇到第一笔有价格的交易时便会失败。失败原因取决于下载文件的顺序，而不是数据有误。
TRADE_SCHEMA = {
    "code": pl.Utf8,
    "timestamp": pl.Date,
    "shares": pl.Float64,
    "price": pl.Float64,
    "direction": pl.Utf8,
    "issuer": pl.Utf8,
    "owner": pl.Utf8,
    "n_owners": pl.Int64,
    "title": pl.Utf8,
}

df = pl.DataFrame(rows, schema=TRADE_SCHEMA).with_columns(
    pl.col("code").replace_strict(CODE_MAP, default="Unknown").alias("transaction_type")
)
accounting = pl.DataFrame(per_file)
print(f"Filings parsed: {len(per_file)}")
print(f"Common-stock trades extracted: {len(df)}")

# %% [markdown]
# <a id="reconciling-against-the-raw-files"></a>
#
# ### 与原始文件核对
#
# 检查解析器是否完整，不能依赖解析器本身。直接统计文件文本中的起始标签，不使用上方解析代码：它不依赖元素路径、schema
# 或被跳过的区块，因此两种计数一致才是独立证据，而非自我验证。文件中的每笔交易随后都应恰好归入三类之一：已提取、
# 作为衍生品排除，或因信息不完整而排除。

# %%
raw_text = [f.read_text(errors="replace") for f in downloaded]
raw_common = sum(text.count("<nonDerivativeTransaction>") for text in raw_text)
raw_derivative = sum(text.count("<derivativeTransaction>") for text in raw_text)

extracted = len(df)
excluded_derivative = int(accounting["n_derivative"].sum())
excluded_incomplete = int(accounting["n_incomplete"].sum())

print(f"Transaction blocks in the raw XML: {raw_common + raw_derivative}")
print(f"  common stock: {raw_common}")
print(f"  derivative:   {raw_derivative}")
print(f"Rows extracted: {extracted}")
print(f"Excluded as derivative: {excluded_derivative}")
print(f"Excluded as incomplete: {excluded_incomplete}")
assert extracted + excluded_incomplete == raw_common, "common-stock blocks are unaccounted for"
assert excluded_derivative == raw_derivative, "derivative blocks are unaccounted for"

# %% [markdown]
# <a id="the-panel"></a>
#
# ### 交易面板
#
# 在据此进行任何计算前，应先直接检查面板：它覆盖哪些发行人、出现了哪些内部人、日期范围是什么，以及是否有申报文件报告了
# 多位持有人。

# %%
print(f"Issuers: {df['issuer'].unique().to_list()}")
print(f"Insiders: {df['owner'].n_unique()}")
print(f"Trade dates: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"Filings with more than one reporting owner: {int((accounting['n_owners'] > 1).sum())}")
df.head(10)

# %% [markdown]
# <a id="frequency-against-volume"></a>
#
# ### 交易频率与成交量
#
# 统计交易笔数和汇总股数回答的是不同问题；下方两张图的结论并不一致，因为内部人交易量中大部分并非交易决策。应将两项
# 指标都按股数排序并对照阅读：推动最多股票数量的代码，并不是出现频率最高的代码；若特征只使用其中一项计数，就会继承
# 相应指标的偏差。

# %%
summary = (
    df.group_by("transaction_type")
    .agg(pl.len().alias("n_trades"), pl.col("shares").sum().alias("total_shares"))
    .sort("total_shares", descending=True)
)
summary

# %%
types = summary["transaction_type"].to_list()
# 成交量最大的类别用琥珀色表示，其余类别用石板灰表示，以便按位置和颜色对照两张图。
bar_colors = [COLORS["amber"] if i == 0 else COLORS["slate"] for i in range(len(types))]

fig = make_subplots(
    rows=1,
    cols=2,
    shared_yaxes=True,
    subplot_titles=("Trades reported", "Shares traded"),
    horizontal_spacing=0.08,
)
fig.add_trace(
    go.Bar(y=types, x=summary["n_trades"], orientation="h", marker_color=bar_colors),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(y=types, x=summary["total_shares"], orientation="h", marker_color=bar_colors),
    row=1,
    col=2,
)
fig.update_yaxes(autorange="reversed")
fig.update_xaxes(title_text="Trades", row=1, col=1)
fig.update_xaxes(title_text="Shares", row=1, col=2)
fig.update_layout(
    title="The most frequent transaction code is not the one that moves the most stock",
    showlegend=False,
    height=340,
)
show_plotly_with_alt(
    fig,
    "Two horizontal bar panels sharing a category axis of transaction types, ordered by share volume. The left panel counts trades and the right counts shares, and the type leading the right panel is far down the left one.",
)

# %% [markdown]
# ---
# <a id="part-4-who-traded-and-for-how-much"></a>
#
# ## 第 4 部分：谁进行了交易，交易金额是多少
#
# 只保留两种决策类代码，并按内部人汇总，就能得到按金额加权的情况。计算金额需要价格，而 Form 4 并非总会提供价格：赠与
# 没有价格，转让给发行人的交易价格也可能在其他位置单独申报。本单元要避免将股数乘以缺失价格的错误，因此无价格记录的行
# 单独计数，不纳入金额合计。

# %%
priced = pl.col("price").is_not_null()
by_insider = (
    df.filter(pl.col("code").is_in(DECISION_CODES))
    .group_by(["owner", "transaction_type"])
    .agg(
        pl.len().alias("trades"),
        pl.col("shares").sum().alias("total_shares"),
        pl.when(priced)
        .then(pl.col("shares") * pl.col("price"))
        .otherwise(0.0)
        .sum()
        .alias("value"),
        (~priced).sum().alias("unpriced_trades"),
        pl.when(~priced).then(pl.col("shares")).otherwise(0.0).sum().alias("unpriced_shares"),
    )
    .sort("value", descending=True)
)
by_insider

# %% [markdown]
# 每位内部人按买卖方向各绘制一根柱，展示按内部人汇总的用途。内部人卖出通常分散在许多人和许多小额交易中，因为股票薪酬
# 会通过这种方式变现；而买入即使发生，也往往集中在某一个人、某一次决策上。若特征不按金额加权而直接将两者抵消，就会
# 把这种情况误读为均衡。

# %%
labels = [f"{o} ({t})" for o, t in zip(by_insider["owner"], by_insider["transaction_type"])]
value_colors = [
    COLORS["amber"] if t == "Purchase" else COLORS["slate"] for t in by_insider["transaction_type"]
]

fig = go.Figure(
    go.Bar(
        y=labels,
        x=by_insider["value"] / 1e6,
        orientation="h",
        marker_color=value_colors,
    )
)
fig.update_yaxes(autorange="reversed")
fig.update_layout(
    title="Insider buying concentrates where selling is spread across many reporters",
    xaxis_title="Value of priced open-market trades (USD millions)",
    height=360,
    margin=dict(l=210),
)
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of the value of priced open-market trades for each insider and direction, with purchases in amber and sales in slate. A single purchase bar is longer than all the sale bars together.",
)

# %% [markdown]
# ---
# <a id="key-takeaways"></a>
#
# ## 核心结论
#
# 1. Form 4 是结构精简且稳定的 XML；每个交易区块将该笔交易的代码、日期、股数和价格关联在一起。应使用 XML 解析器读取：
#    对整份文档文本使用正则表达式无法识别区块边界，可能交错匹配不同交易之间以及普通股与衍生品表格中的字段。
# 2. 当解析结果能够与输入核对时，解析器才算完成。应通过独立于解析器的方法统计原始文件中的交易区块，并说明每个区块是
#    被提取还是因何种原因排除。若解析循环中静默执行 `continue`，面板就可能在无人察觉的情况下丢失行。
# 3. 交易代码决定一行记录是否有信息价值。公开市场买入和卖出属于决策；授予、行权、为缴税扣留股份和赠与属于薪酬事件，
#    却占交易股数的大部分。基于该面板构造特征时，应先按代码筛选。
# 4. Form 4 缺少价格是常见情况，并非数据错误；计算金额时必须明确排除这些行。若用零代替缺失价格，合计看似完整，实际
#    会低估所有无价格记录的金额。
# 5. Form 4 可能由多人联合提交，申报所有人是一个列表而非单个姓名。若始终读取最先出现的姓名，遇到多人申报时就会把
#    交易归到错误的内部人名下。
# 6. 交互式单公司分析可通过 [`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb) 使用同一数据；此处的原始解析流程
#    可以扩展到许多发行人，也使上面的核对成为可能。
