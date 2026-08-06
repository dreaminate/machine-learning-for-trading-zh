"""为案例分析加载按期间分层的 benchmark 指标。

``case_studies/{cs}/benchmark/`` 中的 benchmark parquet 同时覆盖 validation
和 holdout 期间。比较策略 holdout 与 benchmark holdout 等同期间结果时，
**读取方必须选择对应期间的数据块**。若在期间对比中使用 overall 指标，
会混合不同窗口。

以下是下载案例工件中 JSON 文件的结构：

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

    使用 ``dt.date()`` 比较不受时区影响，可绕开不含时区与含时区 Datetime
    之间的转换风险。Polars 在转换时会静默地将无时区数据视为 UTC；若 parquet
    使用非 UTC 时区，这种处理会移动期间边界。
    """
    if isinstance(v, _date):
        return v
    return _date.fromisoformat(str(v)[:10])


def load_benchmark_metrics(
    case_study: str,
    label: str,
    period: Period = "overall",
) -> dict | None:
    """返回指定期间的 {sharpe, cagr, vol, n_periods} 数据块。

    JSON 缺失或指定数据块未写入时返回 None，例如案例没有 holdout 窗口时的
    holdout 数据块。
    """
    p = benchmark_dir(case_study) / f"{label}.json"
    if not p.exists():
        return None
    meta = json.loads(p.read_text())
    bp = meta.get("by_period")
    if bp is None:
        # 旧版文件没有分层信息，只有 overall 指标具有明确含义
        if period == "overall":
            return {k: meta[k] for k in ("sharpe", "cagr", "vol", "n_periods") if k in meta}
        return None
    return bp.get(period)


def load_benchmark_returns(
    case_study: str,
    label: str,
    period: Period = "overall",
) -> pl.DataFrame:
    """返回按指定期间切片的日频 ``ew_return`` 序列。

    期间边界以 JSON 中的 ``by_period.{validation,holdout}_window`` 为准。
    JSON 存在时，``by_period`` 是权威来源；窗口缺失表示写入方没有生成该期间，
    例如 ``ho_df.height < 2``，此时读取方得到空 DataFrame，不会静默地从
    ``setup.yaml`` 重新推导。仅当 JSON 缺失，即处理未分层的旧版文件时，
    才回退到 ``setup.yaml.evaluation.{holdout_start, holdout_end}``。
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
        # JSON 是权威来源，按写入方记录的窗口处理
        bp = json.loads(json_p.read_text()).get("by_period", {}) or {}
        window = bp.get(f"{period}_window")
        if not window:
            return pl.DataFrame()
        start = _to_date(window[0])
        end = _to_date(window[1])
        return df.filter(
            (pl.col("timestamp").dt.date() >= start) & (pl.col("timestamp").dt.date() <= end)
        )

    # 旧版后备路径：从 setup.yaml 推导边界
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
