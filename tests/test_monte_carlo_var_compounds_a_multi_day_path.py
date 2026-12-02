import ast
from pathlib import Path

import numpy as np
import pytest
from scipy import stats


# 只执行 Notebook 中的函数，跳过顶层的数据和绘图单元。
def _load_function(name, namespace=None):
    path = Path(__file__).resolve().parents[1] / "19_risk_management/01_var_cvar.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"np": np, "stats": stats, "N_MC_SIMULATIONS": 10_000, "SEED": 42}
    ns.update(namespace or {})
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


def test_a_multi_period_loss_cannot_exceed_the_capital_at_risk():
    """把简单收益直接相加，可使纯多头路径呈现超过本金的损失。

    只要每个 r > -1，就有 prod(1 + r) >= 0，复利定义自然把多期收益的下界限定为 -100%。直接相加缺少该下界，在长期限、高波动条件下会报出大于投入本金的损失。
    """
    monte_carlo_var = _load_function("monte_carlo_var")
    # 使用离散较大、近似高斯的收益，拟合 t 分布的自由度较高，单次抽样不会达到 -100% 下界，但连续 100 次抽样之和的 5% 尾部会低于 -100%。
    rng = np.random.default_rng(7)
    returns = rng.normal(0.0, 0.12, size=4_000)
    var = monte_carlo_var(returns, confidence=0.95, n_simulations=10_000, horizon=100)
    assert var < 1.0, f"a 100-day VaR of {var:.4f} is a loss above 100% of capital"


def test_the_support_guard_leaves_an_ordinary_daily_series_alone():
    """只应拒绝越过可行收益下界的抽样，Notebook 的正常调用应保持可用。

    若把限制用在累计收益上，或比较方向有误，就会拒绝生成图 19.2 的单日调用。这里使用接近真实 SPY 日收益的量级，拟合 t 分布具有厚尾，单日抽样却极少接近 -100%。
    """
    monte_carlo_var = _load_function("monte_carlo_var")
    rng = np.random.default_rng(0)
    returns = rng.standard_t(5, size=2_000) * 0.01
    for confidence in (0.90, 0.95, 0.99):
        var = monte_carlo_var(returns, confidence=confidence, horizon=1)
        # 对日波动率约 1% 的序列，单日 VaR 应在合理量级，远低于本金。
        assert 0.001 < var < 0.10, f"{confidence:.0%} one-day VaR of {var:.4f} is implausible"


def test_a_return_at_or_below_minus_one_is_refused():
    """拟合的 t 分布可能抽到低于 -100% 的收益，复利后会出现负财富。"""
    monte_carlo_var = _load_function("monte_carlo_var")
    # 离散程度较高的厚尾样本会使拟合 t 分布抽到超出 -100% 下界的值。
    returns = np.array([-0.95, 0.95] * 100 + [-3.0, 3.0] * 10)
    with pytest.raises(ValueError, match="at or below -100%"):
        monte_carlo_var(returns, confidence=0.99, n_simulations=200_000, horizon=5)
