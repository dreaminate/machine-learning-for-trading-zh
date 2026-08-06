"""各章教学 notebook 使用的预测缓存。

以内容寻址的 spec hash 为键缓存 long-form 预测 DataFrame，使重新运行可视化或
解释单元时无需重新训练上游阶段。缓存文件位于：

    {chapter_dir}/output/predictions/{notebook_id}/{spec_hash}.parquet

该目录已加入 gitignore。

DataFrame schema 的必需字段：

    date    -- 标识预测期的取值
    symbol  -- 标识资产的取值
    y_pred  -- float，模型预测
    y_true  -- float，已实现前瞻收益

可选字段：

    forecaster -- 字符串标签；当一个 notebook 将 Constant、AR(1)、EWMA 等
                  多种 forecaster 堆叠到同一 DataFrame 时使用。

典型用法：

    from utils.predictions_cache import load_predictions, save_predictions

    spec = {
        "data": {"source": "etfs", "start": START_DATE, "end": END_DATE,
                 "max_symbols": MAX_SYMBOLS},
        "model": {"name": "rp_pca", "n_factors": N_FACTORS,
                  "focus_gamma": focus_gamma},
        "forecasters": ["Constant", "AR(1)", "EWMA"],
    }
    cached = load_predictions(chapter=14, notebook_id="rp_pca", spec=spec)
    if cached is None:
        # ... 执行开销较高的 Stage 1-3，并构建 long-form `frame` ...
        save_predictions(chapter=14, notebook_id="rp_pca", spec=spec, frame=frame)
        cached = frame

    # 下游代码使用 `cached` 绘图或汇总 IC。

spec 字典就是缓存契约：任何会实质改变预测的取值都必须写入其中。具有相同 spec
hash 的两次运行会共享缓存；若修改超参数却未更新 spec，将静默复用过期预测。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl

from utils.paths import get_chapter_dir

REQUIRED_COLUMNS = ("date", "symbol", "y_pred", "y_true")
KEY_LENGTH = 12


def predictions_cache_key(spec: dict) -> str:
    """返回标准化 spec 的 SHA-1 hash 前 12 位十六进制字符。"""
    payload = json.dumps(spec, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:KEY_LENGTH]


def predictions_cache_path(chapter: int | str, notebook_id: str, spec: dict) -> Path:
    """返回确定性的 parquet 路径，不创建文件或父目录。"""
    root = get_chapter_dir(chapter) / "output" / "predictions" / notebook_id
    return root / f"{predictions_cache_key(spec)}.parquet"


def load_predictions(chapter: int | str, notebook_id: str, spec: dict) -> pl.DataFrame | None:
    """返回缓存的预测 DataFrame；缓存不存在时返回 None。"""
    path = predictions_cache_path(chapter, notebook_id, spec)
    if not path.exists():
        return None
    return pl.read_parquet(path)


def save_predictions(chapter: int | str, notebook_id: str, spec: dict, frame: pl.DataFrame) -> Path:
    """将预测 DataFrame 写入内容寻址的缓存位置。"""
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(
            f"predictions frame missing required columns {missing}; have {list(frame.columns)}"
        )
    path = predictions_cache_path(chapter, notebook_id, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    return path
