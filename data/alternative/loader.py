"""另类数据加载器：跨资产第三方数据集。

本模块已收窄职责范围：SEC filing（10-K/10-Q/8-K/XBRL）与 13F 已迁移到
``data/equities/loader.py``；on-chain 数据迁移到 ``data/crypto/loader.py``；
CFTC Commitment of Traders 迁移到 ``data/futures/loader.py``。当前只保留真正
跨资产或不属于单一资产类别的数据集：

- news/       - Bloomberg archive、FNSPID 金融新闻标题；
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
    """加载 Bloomberg 新闻 archive，约 47 万条标题及正文。

    数据由 ``data/alternative/news/bloomberg_download.py`` 从 HuggingFace 镜像
    生成，第 22 章将其作为 ESG 检索实验的辅助新闻语料。

    参数：
        start_date: 可选 ``date`` 起始筛选，格式为 YYYY-MM-DD。
        end_date: 可选 ``date`` 结束筛选，格式为 YYYY-MM-DD。

    返回：
        包含 headline、journalists、date、link、article 的 DataFrame。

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

    if start_date:
        data = data.filter(pl.col("date") >= pl.lit(start_date).str.to_datetime())
    if end_date:
        data = data.filter(pl.col("date") <= pl.lit(end_date).str.to_datetime())

    return data


def load_financial_phrasebank(
    agreement: Literal["all", "50", "66", "75", "100"] = "100",
) -> pl.DataFrame:
    """加载 Financial Phrasebank 情绪数据集。

    该学术数据集由人工标注金融语句的 positive、negative、neutral 情绪，是金融
    情绪分析的标准 benchmark。

    参数：
        agreement: 标注者最低一致度：
            - ``"100"``：全部标注者一致，可靠性最高，约 2,264 句；
            - ``"75"``：一致度至少 75%，约 3,453 句；
            - ``"66"``：一致度至少 66%，约 4,217 句；
            - ``"50"``：一致度至少 50%，约 4,846 句；
            - ``"all"``：合并全部一致度级别。

    返回：
        包含 sentence、sentiment/label，以及 ``agreement='all'`` 时的
        agreement_level 字段的 DataFrame。

    来源：Malo et al.（2014），《Good debt or bad debt: Detecting semantic
    orientations in economic texts》。
    覆盖范围：约 4,800 条金融新闻语句。
    """
    base_path = ML4T_DATA_PATH / "alternative" / "text" / "financial_phrasebank"
    parquet_files = list(base_path.glob("*.parquet")) if base_path.exists() else []

    if not parquet_files:
        raise DataNotFoundError(
            dataset_name="Financial Phrasebank",
            path=base_path,
            readme="data/alternative/text/README.md",
            instructions=(
                "Download from HuggingFace (takala/financial_phrasebank) and save as\n"
                f"  {base_path}/sentences_{{agreement}}.parquet\n\n"
                "See data/alternative/text/README.md for the download script."
            ),
        )

    data = pl.read_parquet(parquet_files)

    if agreement != "all" and "agreement" in data.columns:
        min_agreement = int(agreement) / 100
        data = data.filter(pl.col("agreement") >= min_agreement)

    return data
