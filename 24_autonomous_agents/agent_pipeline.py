"""聚合计算、校准和评估函数。

本模块仅包含纯数学计算，不定义智能体类。每个智能体类都在相应教学 Notebook 中逐步构建（NB04 的
ResearchAgent、NB07 的 DebateAgent、NB08 的 SupervisorAgent 和 AIAForecaster），并在辅助模块中
提供相同实现以供下游复用：ResearchAgent 位于 ``agent_research``，DebateAgent 和 SupervisorAgent
位于 ``agent_specialists``。
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from agent_schemas import AggregationResult


def validate_probabilities(values: Sequence[float]) -> None:
    if len(values) == 0:
        raise ValueError("At least one probability is required")
    if any(isinstance(p, bool) or not math.isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError("Probabilities must be finite and in [0, 1]")


def _validate_scores(predictions: Sequence[float], outcomes: Sequence[float]) -> None:
    validate_probabilities(predictions)
    if len(predictions) != len(outcomes):
        raise ValueError("Predictions and outcomes must have the same length")
    if any(o not in (0, 1) for o in outcomes):
        raise ValueError("Resolved binary outcomes must be 0 or 1")


def _validate_bootstrap(n_boot: int, alpha: float) -> None:
    if not isinstance(n_boot, int) or n_boot < 1 or not 0 < alpha < 1:
        raise ValueError("n_boot must be positive and alpha must be in (0, 1)")


def _validate_extremization(base: float, d: float | None, correlation: float) -> None:
    validate_probabilities([base])
    if not math.isfinite(correlation) or not 0 <= correlation <= 1:
        raise ValueError("Correlation must be finite and in [0, 1]")
    if d is not None and (not math.isfinite(d) or d <= 0):
        raise ValueError("Extremization factor must be finite and positive")


# ---------------------------------------------------------------------------
# 概率截断
# ---------------------------------------------------------------------------


def clamp_prob(p: float, eps: float = 1e-6) -> float:
    """将概率截断到 (eps, 1-eps)，以避免 log(0)。"""
    validate_probabilities([p])
    if not 0 < eps < 0.5:
        raise ValueError("eps must be in (0, 0.5)")
    return max(eps, min(1.0 - eps, p))


# ---------------------------------------------------------------------------
# Platt 缩放/极值化
# ---------------------------------------------------------------------------


def platt_scale(p: float, a: float, d: float = 1.0) -> float:
    r"""AIA Forecaster 论文中介绍的 Platt 缩放。

    $$p' = \frac{d \cdot p^a}{d \cdot p^a + (1-p)^a}$$

    - $a > 1$ 会使概率远离 0.5（对应信心不足的智能体）。
    - $a < 1$ 会使概率趋近 0.5（对应过度自信的智能体）。
    - $d$ 会非对称地移动中点。
    """
    p = clamp_prob(p)
    num = d * (p**a)
    den = num + ((1.0 - p) ** a)
    return float(num / den)


def logodds_extremize(p: float, a: float) -> float:
    r"""在对数胜算空间中进行的另一种校准方法。

    $$p' = \sigma(a \cdot \text{logit}(p))$$

    与 Platt 缩放效果相同，但在对数胜算空间中操作。
    """
    p = clamp_prob(p)
    logit = math.log(p / (1.0 - p))
    return float(1.0 / (1.0 + math.exp(-a * logit)))


# 逐模型校准参数 d 的示例值——仅作为起点，并非来自 AIA Forecaster 论文。该论文（Alur 等，2025）
# 建议所有预测者统一使用 d = sqrt(3)（Neyman 和 Roughgarden，2022），并有意避免逐模型调参以防止
# 过拟合。请使用自己的已解决问题预测，通过 find_optimal_d 调整；生产路径使用 find_optimal_d 或 DEFAULT_D。
MODEL_CALIBRATION_D: dict[str, float] = {
    "claude-sonnet-4-20250514": 1.5,
    "claude-3-5-sonnet": 1.5,
    "claude-3-5-sonnet-20241022": 1.5,
    "claude-3-5-haiku": 1.6,
    "claude-3-opus": 1.4,
    "gpt-4o": 1.8,
    "gpt-4o-2024-08-06": 1.8,
    "gpt-4o-mini": 1.9,
    "gpt-4.1-mini": 1.8,
}

DEFAULT_D = math.sqrt(3)  # 约 1.732（AIA 论文建议值）


def get_model_calibration_d(model: str) -> float:
    """获取特定 LLM 模型建议使用的校准参数 d。"""
    if model in MODEL_CALIBRATION_D:
        return MODEL_CALIBRATION_D[model]
    for known, d_val in MODEL_CALIBRATION_D.items():
        if model.startswith(known.split("-")[0]):
            return d_val
    return DEFAULT_D


# ---------------------------------------------------------------------------
# Neyman 极值化（多智能体聚合）
# ---------------------------------------------------------------------------


def neyman_extremize(
    probabilities: Sequence[float],
    base: float = 0.5,
    d: float | None = None,
    correlation: float = 0.5,
) -> AggregationResult:
    r"""用于聚合多个预测的 Neyman 极值化。

    考虑预测者之间的相关性，并在预测者意见一致时将聚合结果从基准率向外推移。

    $$d = \sqrt{\frac{n}{1 + (n-1)\rho}}$$

    $$p_{\text{extreme}} = (p_{\text{mean}} - \text{base}) \cdot d + \text{base}$$

    $\rho = 0$（相互独立）时：$d = \sqrt{n}$。
    $\rho = 1$（完全相同）时：$d = 1$（不进行极值化）。
    """
    validate_probabilities(probabilities)
    _validate_extremization(base, d, correlation)

    n = len(probabilities)
    p_mean = sum(probabilities) / n

    if d is None:
        effective_n = n / (1 + (n - 1) * correlation)
        d = math.sqrt(effective_n)
        d = max(1.0, min(3.0, d))

    p_extreme = (p_mean - base) * d + base
    p_extreme = max(0.01, min(0.99, p_extreme))

    return AggregationResult(
        method="neyman",
        raw_probability=round(p_mean, 4),
        extremized_probability=round(p_extreme, 4),
        extremization_factor=round(d, 4),
        input_probabilities=list(probabilities),
        effective_n=round(d**2, 2),
    )


def neyman_extremize_weighted(
    probabilities: Sequence[float],
    weights: Sequence[float],
    base: float = 0.5,
    d: float | None = None,
    correlation: float = 0.5,
) -> AggregationResult:
    r"""使用置信度权重的加权 Neyman 极值化。

    当预测者的置信度水平不同时，使用赫芬达尔指数计算有效样本量。

    $$\text{HI} = \sum w_i^2, \quad n_{\text{eff}} = \frac{1}{\text{HI}}$$
    """
    validate_probabilities(probabilities)
    _validate_extremization(base, d, correlation)
    if len(probabilities) != len(weights):
        raise ValueError("probabilities and weights must have same length")
    if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("Weights must be finite, nonnegative, and have a positive sum")

    # 归一化权重
    total_w = sum(weights)
    norm_w = [w / total_w for w in weights] if total_w > 0 else [1.0 / len(weights)] * len(weights)

    # 加权均值
    p_mean = sum(p * w for p, w in zip(probabilities, norm_w, strict=False))

    if d is None:
        herfindahl = sum(w**2 for w in norm_w)
        effective_n = 1.0 / herfindahl if herfindahl > 0 else 1.0
        effective_n = effective_n / (1 + (effective_n - 1) * correlation)
        d = math.sqrt(effective_n)
        d = max(1.0, min(3.0, d))
    else:
        effective_n = d**2

    p_extreme = (p_mean - base) * d + base
    p_extreme = max(0.01, min(0.99, p_extreme))

    return AggregationResult(
        method="neyman_weighted",
        raw_probability=round(p_mean, 4),
        extremized_probability=round(p_extreme, 4),
        extremization_factor=round(d, 4),
        input_probabilities=list(probabilities),
        input_weights=list(weights),
        effective_n=round(effective_n, 2),
    )


# ---------------------------------------------------------------------------
# 校准优化
# ---------------------------------------------------------------------------


@dataclass
class CalibrationResult:
    """校准参数优化结果。"""

    optimal_d: float
    brier_before: float
    brier_after: float
    improvement_pct: float


def find_optimal_d(
    forecasts: Sequence[float],
    outcomes: Sequence[int | float],
    d_range: tuple[float, float] = (0.5, 3.0),
    n_steps: int = 50,
) -> CalibrationResult:
    """通过历史数据网格搜索找到最优校准参数 d。

    有已解决问题的预测时，可使用此函数调整校准参数。
    """
    _validate_scores(forecasts, outcomes)
    if n_steps < 1 or not all(math.isfinite(d) and d > 0 for d in d_range):
        raise ValueError("Calibration requires positive finite factors and n_steps")
    if d_range[0] > d_range[1]:
        raise ValueError("Calibration range must be ordered")

    def _brier(p: float, y: float) -> float:
        return (p - y) ** 2

    baseline = [logodds_extremize(p, 1.0) for p in forecasts]
    brier_before = sum(_brier(p, float(o)) for p, o in zip(baseline, outcomes, strict=False)) / len(
        forecasts
    )

    best_d, best_brier = 1.0, brier_before
    step = (d_range[1] - d_range[0]) / n_steps

    for i in range(n_steps + 1):
        d_val = d_range[0] + i * step
        calibrated = [logodds_extremize(p, d_val) for p in forecasts]
        brier = sum(_brier(p, float(o)) for p, o in zip(calibrated, outcomes, strict=False)) / len(
            forecasts
        )
        if brier < best_brier:
            best_brier = brier
            best_d = d_val

    improvement = (brier_before - best_brier) / brier_before * 100 if brier_before > 0 else 0

    return CalibrationResult(
        optimal_d=round(best_d, 3),
        brier_before=round(brier_before, 4),
        brier_after=round(best_brier, 4),
        improvement_pct=round(improvement, 1),
    )


# ---------------------------------------------------------------------------
# 评估指标
# ---------------------------------------------------------------------------


def brier_score(predictions: Sequence[float], outcomes: Sequence[float]) -> float:
    """计算预测概率和实际结果之间的均方误差。

    完美得分为 0.0；随机预测（0.5）的得分为 0.25；最差得分为 1.0。
    """
    _validate_scores(predictions, outcomes)
    return sum((p - o) ** 2 for p, o in zip(predictions, outcomes, strict=True)) / len(predictions)


def brier_ci(
    predictions: Sequence[float],
    outcomes: Sequence[float],
    n_boot: int = 20000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """对 Brier 分数进行自助抽样，计算置信区间。

    少量已解决问题上的 Brier 分数估计噪声很大，单一点估计容易诱导出数据无法支持的排名。应对问题进行
    有放回重采样，并在报告得分时同时给出区间。
    """
    _validate_scores(predictions, outcomes)
    _validate_bootstrap(n_boot, alpha)
    rng = random.Random(seed)
    k = len(predictions)
    losses = [(p - o) ** 2 for p, o in zip(predictions, outcomes, strict=True)]
    scores = []
    for _ in range(n_boot):
        idx = [rng.randrange(k) for _ in range(k)]
        scores.append(sum(losses[i] for i in idx) / k)
    scores.sort()
    return (scores[int((alpha / 2) * n_boot)], scores[int((1 - alpha / 2) * n_boot)])


def brier_diff_ci(
    predictions_a: Sequence[float],
    predictions_b: Sequence[float],
    outcomes: Sequence[float],
    n_boot: int = 20000,
    alpha: float = 0.05,
    seed: int = 1,
) -> tuple[float, float]:
    """对一个面板上的*配对* Brier 分数差（A − B）进行自助抽样并计算置信区间。

    配对比较很重要：两种配置会在同一组重采样问题上评分，因此相同的问题难度会相互抵消。若区间包含
    零，说明该面板无法区分这两种配置。
    """
    _validate_scores(predictions_a, outcomes)
    _validate_scores(predictions_b, outcomes)
    _validate_bootstrap(n_boot, alpha)
    rng = random.Random(seed)
    k = len(outcomes)
    losses = [
        (a - o) ** 2 - (b - o) ** 2
        for a, b, o in zip(predictions_a, predictions_b, outcomes, strict=True)
    ]
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(k) for _ in range(k)]
        diffs.append(sum(losses[i] for i in idx) / k)
    diffs.sort()
    return (diffs[int((alpha / 2) * n_boot)], diffs[int((1 - alpha / 2) * n_boot)])


def log_score(predictions: Sequence[float], outcomes: Sequence[float], eps: float = 1e-12) -> float:
    """交叉熵损失。分数越低越好，完美得分为 0.0。"""
    _validate_scores(predictions, outcomes)
    if not 0 < eps < 0.5:
        raise ValueError("eps must be in (0, 0.5)")
    total = 0.0
    for p, o in zip(predictions, outcomes, strict=False):
        p = max(eps, min(1 - eps, p))
        total += -(o * math.log(p) + (1 - o) * math.log(1 - p))
    return total / len(predictions)


def sharpness(predictions: Sequence[float]) -> float:
    """计算与 0.5 的平均距离。数值越高，预测越果断。取值范围为 [0, 0.5]。"""
    validate_probabilities(predictions)
    return sum(abs(p - 0.5) for p in predictions) / len(predictions)


def expected_calibration_error(
    predictions: Sequence[float],
    outcomes: Sequence[float],
    n_bins: int = 10,
) -> float:
    """计算期望校准误差，即按各区间加权的 |平均预测值 - 平均观测值|。"""
    _validate_scores(predictions, outcomes)
    bins = reliability_bins(list(predictions), list(outcomes), n_bins)
    n = len(predictions)
    return sum(b["count"] / n * abs(b["avg_predicted"] - b["avg_observed"]) for b in bins)


def reliability_bins(
    predictions: list[float],
    outcomes: list[float],
    n_bins: int = 5,
) -> list[dict]:
    """为可靠性/校准曲线划分预测区间。"""
    _validate_scores(predictions, outcomes)
    if not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")

    bins: list[dict] = []
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        mask = [(lo <= p < hi) or (i == n_bins - 1 and p == hi) for p in predictions]
        bin_preds = [p for p, m in zip(predictions, mask, strict=False) if m]
        bin_outcomes = [o for o, m in zip(outcomes, mask, strict=False) if m]

        if bin_preds:
            bins.append(
                {
                    "bin": i,
                    "lo": lo,
                    "hi": hi,
                    "count": len(bin_preds),
                    "avg_predicted": sum(bin_preds) / len(bin_preds),
                    "avg_observed": sum(bin_outcomes) / len(bin_outcomes),
                }
            )
    return bins
