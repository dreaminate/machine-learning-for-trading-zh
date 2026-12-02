import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from case_studies.utils.uncertainty import compute_paired_uncertainty

NOTEBOOK = Path(__file__).resolve().parents[1] / "26_mlops_governance/03_safe_model_rollout.py"
SESSIONS = 63


def _run_gate(incumbent_returns: np.ndarray, candidate_returns: np.ndarray) -> dict:
    """执行 Notebook 自身的晋级逻辑，从影子运行统计量一直算到最终决定。

    沿用 Notebook 中的设置、Sharpe 和回撤函数，以及从 `shadow_stats = ...` 到 `failed = ...` 的所有顶层语句，只跳过显示和打印。测试仅提供影子组合和两项相似度指标。两项相似度均高于阈值，使 Sharpe 相关标准决定结果。
    """
    module = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    nodes, in_gate = [], False
    for node in module.body:
        target = node.targets[0] if isinstance(node, ast.Assign) else None
        name = getattr(target, "id", None) or getattr(node, "name", None)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            if name and name.isupper():
                nodes.append(node)
        elif name in {"annualized_sharpe", "max_drawdown"}:
            nodes.append(node)
        if name == "shadow_stats":
            in_gate = True
        if in_gate and not isinstance(node, ast.Expr):
            nodes.append(node)
        if name == "failed":
            break
    ns = {
        "np": np,
        "pd": pd,
        "dataclass": dataclass,
        "compute_paired_uncertainty": compute_paired_uncertainty,
        "incumbent": "incumbent",
        "candidate": "candidate",
        "shadow_pivot": pd.DataFrame(
            {"incumbent": incumbent_returns, "candidate": candidate_returns}
        ),
        "shadow_dates": list(range(SESSIONS)),
        "signal_correlation": 0.95,
        "position_agreement": [0.9] * SESSIONS,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), ns)
    return ns


def _with_sharpe_gap(incumbent: np.ndarray, candidate: np.ndarray, gap: float) -> np.ndarray:
    """平移候选模型的均值，使其年化 Sharpe 比现有模型高 `gap`。"""
    scale = np.sqrt(252)
    target = scale * incumbent.mean() / incumbent.std(ddof=1) + gap
    return candidate - candidate.mean() + target * candidate.std(ddof=1) / scale


def test_an_effect_sized_gap_inside_the_paired_noise_is_held():
    """增幅即使超过 MIN_SHARPE_IMPROVEMENT，只要配对差值与噪声无法区分，就应维持影子运行。

    在 63 个交易时段内，若两个组合的日收益相关性约为 0.4，配对 Sharpe 差的 95% 区间可跨越数个 Sharpe 单位，1.0 的差距仍可能来自噪声。旧规则把 0.20 的效应量阈值当作噪声检验，会让这个模型晋级。
    """
    rng = np.random.default_rng(4)
    common = rng.normal(0, 0.01, SESSIONS)
    incumbent = 0.0002 + 0.6 * common + 0.8 * rng.normal(0, 0.01, SESSIONS)
    candidate = _with_sharpe_gap(
        incumbent, 0.6 * common + 0.8 * rng.normal(0, 0.01, SESSIONS), gap=1.0
    )
    ns = _run_gate(incumbent, candidate)
    assert ns["sharpe_improvement"] == pytest.approx(1.0)
    assert not ns["promotion_passed"]
    assert ns["failed"] == ["Sharpe difference p-value"]


def test_a_consistent_gain_on_the_same_sessions_still_promotes():
    """对照：候选模型几乎每天都以明显超过自身跟踪噪声的幅度跑赢现有模型时，应满足全部标准并晋级。"""
    rng = np.random.default_rng(1)
    incumbent = rng.normal(0.0002, 0.01, SESSIONS)
    candidate = incumbent + 0.002 + rng.normal(0, 0.0005, SESSIONS)
    ns = _run_gate(incumbent, candidate)
    assert ns["sharpe_improvement"] > 2.0
    assert ns["promotion_passed"], ns["failed"]
