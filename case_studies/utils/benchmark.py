"""加载按时期划分的基准指标，供案例分析使用。

``case_studies/{cs}/benchmark/`` 中的基准 parquet 同时包含验证期和 holdout 时期。
**比较策略与基准的 holdout 表现时，调用方必须读取相应时期的数据块**。若使用整体
指标进行分时期比较，就会混合不同时间窗口。

该文件与仓库一同跟踪，作为发布输入。JSON schema：

    {
      "case_study": "etfs",
      "label": "fwd_ret_21d",
      "method": "...",
      "periods_per_year": 252,
      "n_symbols_in_universe": 99,
      "sharpe": ..., "cagr": ..., "vol": ..., "n_periods": ...,
      "ts_min": "...", "ts_max": "...",
      "by_period": {
        "overall":    {"sharpe": ..., "cagr": ..., "vol": ..., "n_periods": ...},
        "validation": {"sharpe": ..., "cagr": ..., "vol": ..., "n_periods": ...},
        "holdout":    {"sharpe": ..., "cagr": ..., "vol": ..., "n_periods": ...},
        "validation_window": ["...", "..."],
        "holdout_window":    ["...", "..."]
      }
    }
"""

from __future__ import annotations

import json
from datetime import date as _date
from pathlib import Path
from typing import Literal

import polars as pl
import yaml

from utils.paths import get_case_study_dir

Period = Literal["overall", "validation", "holdout"]


def benchmark_dir(case_study: str) -> Path:
    return get_case_study_dir(case_study) / "benchmark"


def _to_date(v) -> _date:
    """将以 YYYY-MM-DD 开头的字符串或日期解析为 Python ``date``。

    使用 ``dt.date()`` 进行比较不依赖时区，可以完全避开朴素时间与带时区
    Datetime 转换时的风险（Polars 转换时会静默地将朴素来源视作 UTC，导致
    非 UTC 带时区 parquet 的边界发生偏移）。
    """
    if isinstance(v, _date):
        return v
    return _date.fromisoformat(str(v)[:10])


def load_benchmark_metrics(
    case_study: str,
    label: str,
    period: Period = "overall",
) -> dict | None:
    """返回所请求时期对应的 {sharpe, cagr, vol, n_periods} 数据块。

    JSON 文件缺失或所请求数据块没有填充内容时，返回 None（例如案例研究没有
    holdout 窗口时，其 holdout 数据块为空）。
    """
    p = benchmark_dir(case_study) / f"{label}.json"
    if not p.exists():
        return None
    meta = json.loads(p.read_text())
    bp = meta.get("by_period")
    if bp is None:
        # 旧版文件未按时期划分；只有 overall 整体指标有意义。
        if period == "overall":
            return {k: meta[k] for k in ("sharpe", "cagr", "vol", "n_periods") if k in meta}
        return None
    return bp.get(period)


def load_benchmark_returns(
    case_study: str,
    label: str,
    period: Period = "overall",
) -> pl.DataFrame:
    """返回按所请求时期筛选的每日 ``ew_return`` 序列。

    边界以 JSON 中的 ``by_period.{validation,holdout}_window`` 为准。JSON 存在时，
    其 ``by_period`` 字段具有权威性。缺少窗口表示写入方没有填充该时期的数据
    （例如 ``ho_df.height < 2``），此时调用方会得到空数据框，而不会静默地从
    ``setup.yaml`` 重新推导边界。只有在 JSON 不存在时，才会回退到
    ``setup.yaml.evaluation.{holdout_start, holdout_end}``（适用于旧版未分层文件）。
    """
    p = benchmark_dir(case_study) / f"{label}.parquet"
    if not p.exists():
        return pl.DataFrame()
    df = pl.read_parquet(p)
    if period == "overall":
        return df
    if period not in ("validation", "holdout"):
        raise ValueError(
            f"Unknown period {period!r}. Expected one of: 'overall', 'validation', 'holdout'."
        )

    json_p = benchmark_dir(case_study) / f"{label}.json"
    if json_p.exists():
        # 以 JSON 为准：遵循写入方记录的内容。
        bp = json.loads(json_p.read_text()).get("by_period", {}) or {}
        window = bp.get(f"{period}_window")
        if not window:
            return pl.DataFrame()
        start = _to_date(window[0])
        end = _to_date(window[1])
        return df.filter(
            (pl.col("timestamp").dt.date() >= start) & (pl.col("timestamp").dt.date() <= end)
        )

    # 旧版回退方式：从 setup.yaml 推导边界。
    setup_path = get_case_study_dir(case_study) / "config" / "setup.yaml"
    if not setup_path.exists():
        return df
    setup = yaml.safe_load(setup_path.read_text())
    e = setup.get("evaluation", {})
    hs, he = e.get("holdout_start"), e.get("holdout_end")
    if hs is None or he is None:
        return df if period == "validation" else pl.DataFrame()
    hs_d = _to_date(hs)
    he_d = _to_date(he)
    if period == "validation":
        return df.filter(pl.col("timestamp").dt.date() < hs_d)
    return df.filter(
        (pl.col("timestamp").dt.date() >= hs_d) & (pl.col("timestamp").dt.date() <= he_d)
    )
