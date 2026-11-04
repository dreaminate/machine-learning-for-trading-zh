"""另类数据加载器：跨资产第三方数据集。

本模块已收窄职责范围：SEC 申报文件（10-K/10-Q/8-K/XBRL）与 13F 已迁移到
``data/equities/loader.py``；链上数据迁移到 ``data/crypto/loader.py``；
CFTC 交易者持仓报告迁移到 ``data/futures/loader.py``。当前只保留真正
跨资产或不属于单一资产类别的数据集：

- news/       - Bloomberg 档案、FNSPID 金融新闻标题；
- text/       - Financial Phrasebank 及其他情绪/NLP 语料。
"""

from typing import Literal

import polars as pl

from data.exceptions import DataNotFoundError
from utils import ML4T_DATA_PATH


def load_fnspid(
    symbols: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """加载 FNSPID（Financial News and Stock Price Integration Dataset）。

    数据将金融新闻标题与股票代码关联，用于从文本构建市场信号的研究。数据集覆盖
    1999-2023 年 4,775 家 S&P 500 公司，共 1,570 万条新闻记录。

    参数：
        symbols: 可选股票代码列表，例如 ``["AAPL", "MSFT"]``。
        start_date: 可选起始日期，格式为 YYYY-MM-DD。
        end_date: 可选结束日期，格式为 YYYY-MM-DD。

    返回：
        包含 ticker、date、title/headline、source 等字段的 DataFrame。

    来源：
        HuggingFace: Zihan1004/FNSPID
        GitHub: https://github.com/Zdong104/FNSPID_Financial_News_Dataset

    覆盖范围：1999-2023 年，4,775 家 S&P 500 公司，1,570 万条新闻记录。
    """
    base_path = ML4T_DATA_PATH / "alternative" / "news" / "fnspid"

    if not base_path.exists() or not list(base_path.glob("fnspid*.parquet")):
        raise DataNotFoundError(
            dataset_name="FNSPID Financial News Dataset",
            path=base_path,
            download_script="data/alternative/news/fnspid_download.py",
            readme="data/alternative/news/README.md",
        )

    parquet_files = sorted(base_path.glob("fnspid*.parquet"))
    data = pl.read_parquet(parquet_files[-1])

    col_map = {}
    for col in data.columns:
        col_lower = col.lower()
        if "ticker" in col_lower or "symbol" in col_lower:
            col_map[col] = "ticker"
        elif col_lower == "date" or "time" in col_lower:
            col_map[col] = "timestamp"
    if col_map:
        data = data.rename(col_map)

    if symbols:
        ticker_col = "ticker" if "ticker" in data.columns else "symbol"
        if ticker_col in data.columns:
            data = data.filter(pl.col(ticker_col).is_in(symbols))

    if "timestamp" in data.columns:
        if start_date:
            try:
                data = data.filter(pl.col("timestamp") >= pl.lit(start_date).str.to_date())
            except Exception:
                data = data.filter(pl.col("timestamp") >= start_date)
        if end_date:
            try:
                data = data.filter(pl.col("timestamp") <= pl.lit(end_date).str.to_date())
            except Exception:
                data = data.filter(pl.col("timestamp") <= end_date)

    return data


def load_bloomberg_news(
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """加载 Bloomberg 新闻档案，约 47 万条标题及正文。

    数据由 ``data/alternative/news/bloomberg_download.py`` 从 HuggingFace 镜像
    生成，第 22 章将其作为 ESG 检索实验的辅助新闻语料。

    参数：
        start_date: 可选的 ``timestamp`` 筛选起点（YYYY-MM-DD），包含当日。
        end_date: 可选的 ``timestamp`` 筛选终点（YYYY-MM-DD），包含整个结束日，
            因此保留该日内的全部文章。

    返回：
        包含 headline、journalists、timestamp、link、article 列的 DataFrame。

    说明：
        底层文本版权归 Bloomberg 所有；HuggingFace 镜像仅供研究使用，禁止商业性
        再分发。
    """
    path = ML4T_DATA_PATH / "alternative" / "news" / "bloomberg" / "bloomberg_news.parquet"
    if not path.exists():
        raise DataNotFoundError(
            dataset_name="Bloomberg News Archive",
            path=path,
            download_script="data/alternative/news/bloomberg_download.py",
            readme="data/alternative/news/README.md",
        )

    data = pl.read_parquet(path)
    if "timestamp" not in data.columns and "date" in data.columns:
        data = data.rename({"date": "timestamp"})

    if start_date:
        data = data.filter(pl.col("timestamp").dt.date() >= pl.lit(start_date).str.to_date())
    if end_date:
        data = data.filter(pl.col("timestamp").dt.date() <= pl.lit(end_date).str.to_date())

    return data


# 每个标注一致性等级对应的文件。语料库按等级分别提供文件，
# 而非旧筛选逻辑所假设的、带等级列的单个文件。
_PHRASEBANK_FILES: dict[str, str] = {
    "100": "sentences_allagree.parquet",
    "75": "sentences_75agree.parquet",
    "66": "sentences_66agree.parquet",
    "50": "sentences_50agree.parquet",
}


def load_financial_phrasebank(
    agreement: Literal["all", "50", "66", "75", "100"] = "100",
) -> pl.DataFrame:
    """加载 Financial Phrasebank 情绪数据集。

    由人工标注者为金融句子标注情绪（positive、negative、neutral）的学术数据集，
    是金融情绪分析的标准基准。

    参数：
        agreement: 标注者一致性等级，用于选择一个已发布文件：
            - "100"：所有标注者一致，最可靠，2,264 个句子
            - "75"：一致率至少 75%，3,453 个句子
            - "66"：一致率至少 66%，4,217 个句子
            - "50"：一致率至少 50%，4,846 个句子
            - "all"：磁盘上已有的所有等级，以 `agreement_level` 标记

    返回：
        包含 sentence、label 列的 DataFrame；
        `agreement="all"` 时还包含 `agreement_level`。

    各等级的句子集合相互嵌套，50% 文件包含 100% 文件中的每个句子。
    因此 `agreement="all"` 按设计会在不同等级间重复句子，用于展示某句在哪些等级中仍被保留，
    并非用来构造更大的语料库。

    来源：Malo 等（2014）"Good debt or bad debt: Detecting semantic
            orientations in economic texts"
    """
    base_path = ML4T_DATA_PATH / "alternative" / "text" / "financial_phrasebank"

    def _missing(wanted: str) -> DataNotFoundError:
        return DataNotFoundError(
            dataset_name="Financial Phrasebank",
            path=base_path / wanted if wanted else base_path,
            readme="data/alternative/text/README.md",
            instructions=(
                "Download from HuggingFace (takala/financial_phrasebank) and save as\n"
                f"  {base_path}/sentences_{{allagree,75agree,66agree,50agree}}.parquet\n\n"
                "See data/alternative/text/README.md for the download script."
            ),
        )

    if agreement == "all":
        present = [
            (level, base_path / name)
            for level, name in _PHRASEBANK_FILES.items()
            if (base_path / name).exists()
        ]
        if not present:
            raise _missing("")
        return pl.concat(
            [
                pl.read_parquet(path).with_columns(pl.lit(level).alias("agreement_level"))
                for level, path in present
            ],
            how="vertical_relaxed",
        )

    # 每个等级对应一个文件，因此通过读取哪个文件来选择等级。
    # 旧实现匹配目录中的所有 parquet，再筛选 `agreement` 列，但发布的文件都没有该列；
    # 因而该参数没有实际筛选作用，目录中的第二个文件也会被拼接到结果中。
    name = _PHRASEBANK_FILES[agreement]
    path = base_path / name
    if not path.exists():
        raise _missing(name)

    return pl.read_parquet(path)
