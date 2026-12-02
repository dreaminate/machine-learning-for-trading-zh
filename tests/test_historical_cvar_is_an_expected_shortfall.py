import ast
from pathlib import Path

import numpy as np
from scipy import stats


# 只执行 Notebook 中的函数，跳过顶层的数据和绘图单元。
def _load_function(name):
    path = Path(__file__).resolve().parents[1] / "19_risk_management/01_var_cvar.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"np": np, "stats": stats}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


def _sparse_losers():
    """两条各长 100 天的收益序列，各在不同的三天出现亏损。

    95% 置信水平对应五天的尾部，三天亏损不足以填满它，所以两条序列的第 5 百分位数都落在零这个离散概率质量点上。对 `returns <= quantile` 求条件均值会算错这种常见情形：凡是出现零收益交易日，都可能出现这样的质量点。
    """
    a = np.zeros(100)
    b = np.zeros(100)
    a[:3] = -0.10
    b[3:6] = -0.10
    return a, b


def test_historical_cvar_is_subadditive():
    """第 3 节指出 CVaR 满足次可加性，第 10 节据此讨论分散化收益。

    若分位点上有离散概率质量，对分位点及其以下全部收益取平均不再满足次可加性。单条序列会纳入全部 100 天，结果为 0.003；两条相加后有六天亏损，分位点离开零，得到 0.10。0.10 大于 0.003 + 0.003，违背了文中所称一致性风险度量的性质。
    """
    historical_cvar = _load_function("historical_cvar")
    a, b = _sparse_losers()
    es_a, es_b, es_sum = historical_cvar(a), historical_cvar(b), historical_cvar(a + b)
    assert es_sum <= es_a + es_b + 1e-12, (
        f"ES(A+B)={es_sum:.6f} exceeds ES(A)+ES(B)={es_a + es_b:.6f}"
    )


def test_historical_cvar_averages_the_tail_mass_not_the_whole_sample():
    """阈值上若有重复值，把它们全部纳入会使尾部错误地覆盖整个样本。"""
    historical_cvar = _load_function("historical_cvar")
    a, _ = _sparse_losers()
    assert abs(historical_cvar(a, confidence=0.95) - 0.06) < 1e-12


def test_a_continuous_series_is_unchanged():
    """此 Notebook 打印的风险值均来自连续收益序列。

    没有离散概率质量点时，两种定义至多相差边界观测的小数权重。修正前后都应通过这个对照；若排序或权重错误，测试会失败，图表数值也会变化。
    """
    historical_cvar = _load_function("historical_cvar")
    rng = np.random.default_rng(0)
    returns = rng.standard_t(5, size=10_000) * 0.01
    cutoff = np.percentile(returns, 5)
    conditional_mean = -returns[returns <= cutoff].mean()
    assert abs(historical_cvar(returns, confidence=0.95) - conditional_mean) < 5e-4
