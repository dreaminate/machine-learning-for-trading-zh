import ast
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from ml4t.engineer.features.cross_asset import beta_to_market

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "08_financial_features/03_structural_cross_instrument_features.py"
)
ROWS = 300


def _beta_frame(ca_returns: pl.DataFrame) -> pl.DataFrame:
    """在 `ca_returns` 上执行 Notebook 自身的市场收益连接和滚动 beta 计算。"""
    module = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    nodes = {}
    for node in module.body:
        name = getattr(node.targets[0], "id", None) if isinstance(node, ast.Assign) else None
        if name in {"spy_ret", "ca_with_market", "beta_df"}:
            nodes.setdefault(name, node)
    nodes = [nodes["spy_ret"], nodes["ca_with_market"], nodes["beta_df"]]
    ns = {"pl": pl, "beta_to_market": beta_to_market, "ca_returns": ca_returns}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), ns)
    return ns["beta_df"]


def _panel() -> pl.DataFrame:
    """依次堆叠 SPY 和另一只收益始终为 SPY 两倍的 ETF。"""
    market = np.random.default_rng(0).normal(0, 0.01, ROWS)
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(ROWS)]
    return pl.concat(
        [
            pl.DataFrame({"symbol": "SPY", "timestamp": days, "ret": market}),
            pl.DataFrame({"symbol": "XLK", "timestamp": days, "ret": 2 * market}),
        ]
    )


def test_each_etf_beta_uses_only_its_own_returns():
    """后一只 ETF 的窗口只能读取自身的收益。

    若在整个面板上滚动，XLK 的前几个窗口会混入 SPY 的收益（beta 为 1），算出的 beta 介于 1 与 2 之间。单独按 XLK 滚动时，每个有效 beta 都应等于 2。
    """
    xlk = _beta_frame(_panel()).filter(pl.col("symbol") == "XLK").sort("timestamp")
    reported = xlk["beta_63d"].drop_nulls().to_numpy()
    assert reported.size > 0
    np.testing.assert_allclose(reported, 2.0, rtol=1e-9)


def test_beta_is_reported_only_from_a_full_window():
    """beta_63d 列中的每个有效值都必须使用完整的 63 个交易时段。"""
    xlk = _beta_frame(_panel()).filter(pl.col("symbol") == "XLK").sort("timestamp")
    first = xlk["beta_63d"].is_not_null().arg_max()
    assert first == 62
