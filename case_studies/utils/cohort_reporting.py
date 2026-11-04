"""为 cohort 诊断提供归属判定和呈现辅助函数；遇到异常时拒绝通过。"""

from __future__ import annotations

from typing import Any

MIN_PBO_COMBINATIONS = 10


def cohort_metric_attribution(cohort: dict[str, Any], carrier_hash: str) -> dict[str, Any]:
    """判断 cohort 诊断是否属于选定的 carrier。"""
    leader_hash = cohort.get("leader_hash")
    if not leader_hash:
        raise ValueError("cohort_metrics row has no leader_hash")
    is_carrier = leader_hash == carrier_hash
    subject = "pinned carrier" if is_carrier else f"family cohort leader {leader_hash}"
    return {
        "leader_hash": leader_hash,
        "carrier_hash": carrier_hash,
        "applies_to_carrier": is_carrier,
        "subject": subject,
    }


def reportable_pbo(
    pbo: float | None,
    n_combinations: float | int | None,
    *,
    minimum: int = MIN_PBO_COMBINATIONS,
) -> dict[str, Any]:
    """返回 PBO 呈现结果，并隐藏识别不足的估计值。"""
    count = int(n_combinations) if n_combinations is not None else None
    if pbo is None or count is None:
        return {"value": None, "status": "unavailable", "n_combinations": count}
    if count < minimum:
        return {
            "value": None,
            "status": f"insufficient combinations ({count} < {minimum})",
            "n_combinations": count,
        }
    return {"value": float(pbo), "status": "available", "n_combinations": count}
