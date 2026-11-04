"""发布者必须说明其发布的数值是基于什么范围计算的。

``populate_paired_metrics`` 和 ``compute_and_register`` 都会写入一张表，供策略分析笔记本作为自身结果展示。它们的三个关键字参数
决定这些数值涵盖注册表中的哪些行：

* ``prediction_hashes`` — 案例研究仍认可的总体，
* ``carrier`` — 案例研究报告的沿袭关系，而非按原始 Sharpe 重新排序，
* ``replace_all`` — 本次写入是快照，还是在现有内容上追加。

这三个参数以前都是可选的，并默认采用最宽范围；因此省略它们仍能通过类型检查并运行，生成看似合理的数值，但只要注册表中有笔记本
未报告的内容，结果就会出错。下方测试会调用两个生产方，并断言未说明范围的调用根本不会运行。
"""

from __future__ import annotations

import polars as pl
import pytest

from case_studies.utils import cohort_metrics, paired_metrics
from case_studies.utils.uncertainty import STAGE_SEQUENCE


class _Explorer:
    """最小化的 ``BacktestExplorer`` 替身，用于记录查询所采用的范围。"""

    def __init__(self) -> None:
        self.scopes: list[object] = []

    def best(self, **kwargs):
        self.scopes.append(kwargs.get("prediction_hashes"))
        return pl.DataFrame(
            {
                "backtest_hash": ["bt_leader"],
                "prediction_hash": ["pred_leader"],
                "label": ["fwd_ret_5d"],
                "sharpe": [1.0],
            }
        )

    def champion_lineage(self, prediction_hash):
        blocks = {
            "signal": {"signal": {"method": "top_k"}},
            "allocation": {"allocation": {"method": "risk_parity"}},
            "risk_overlay": {"risk": {"name": "trailing_5pct"}},
            "cost_sensitivity": {"costs": {"commission_bps": 5}},
        }
        lineage: dict = {}
        carried: dict = {}
        for stage in STAGE_SEQUENCE:
            carried = {**carried, **blocks[stage]}
            lineage[stage] = {"backtest_hash": f"bt_{stage}", "_strategy": dict(carried)}
        return lineage


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """让生产方不访问真实注册表；本测试检查的是调用方式，而非数值。"""
    monkeypatch.setattr(paired_metrics, "_populate_pair", lambda *a, **k: {"kind": a[3]})
    monkeypatch.setattr(paired_metrics, "_aligned_returns", lambda cs, h: None)
    monkeypatch.setattr(paired_metrics, "_val_rank1_carrier", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_holdout_lineage_for", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_benchmark_returns_from_artifact", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "register_paired_metrics", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_drop_retired_generations", lambda cs, df: df)


def test_the_paired_producer_will_not_run_without_a_stated_scope(offline: None) -> None:
    """三个参数全部省略时必须失败，不能退回到整个注册表。

    修复前，此调用会返回完整的 pair 行列表：每个范围参数都默认采用最宽解释，因此笔记本若忘记传参，就会基于自身并未报告的行计算
    并发布数值，而任何地方都不会提示这一点。
    """
    with pytest.raises(TypeError) as excinfo:
        paired_metrics.populate_paired_metrics(
            "unit_cs", _Explorer(), periods_per_year=252, verbose=False
        )

    message = str(excinfo.value)
    for name in ("prediction_hashes", "carrier", "replace_all"):
        assert name in message, f"{name} is a scope the caller has to state"


def test_the_cohort_producer_will_not_run_without_a_stated_scope() -> None:
    """``compute_and_register`` 会针对其 population 计算 K，因此必须明确指定范围。

    修复前，此调用会返回一个有值的计数字典，该字典按注册表中的每个 prediction set 计算，包括已退役的 generation；笔记本随后打印的
    deflated Sharpe 也会按案例研究从未报告过的试验次数进行调整。
    """
    with pytest.raises(TypeError) as excinfo:
        cohort_metrics.compute_and_register("unit_cs", verbose=False)

    assert "prediction_hashes" in str(excinfo.value)


def test_the_whole_registry_is_reachable_only_by_naming_it(offline: None) -> None:
    """sentinel 并非默认值的另一个名称：它必须作为宽范围读取传递给查询。

    此测试验证上面两项测试的前提。如果请求整个注册表时没有真正执行全表读取，那么将参数改为必填就会改变仍在使用的调用方所计算的内容，
    而不只是改变它们声明范围的方式。
    """
    from case_studies.utils.uncertainty import ENTIRE_REGISTRY, NO_CARRIER

    explorer = _Explorer()
    paired_metrics.populate_paired_metrics(
        "unit_cs",
        explorer,
        periods_per_year=252,
        verbose=False,
        prediction_hashes=ENTIRE_REGISTRY,
        carrier=NO_CARRIER,
        replace_all=False,
    )
    assert explorer.scopes and all(scope is None for scope in explorer.scopes)

    scoped = _Explorer()
    paired_metrics.populate_paired_metrics(
        "unit_cs",
        scoped,
        periods_per_year=252,
        verbose=False,
        prediction_hashes=["pred_leader"],
        carrier=NO_CARRIER,
        replace_all=False,
    )
    assert scoped.scopes and all(scope == ["pred_leader"] for scope in scoped.scopes)


@pytest.mark.parametrize("omitted", ["prediction_hashes", "carrier", "replace_all"])
def test_each_scope_is_required_on_its_own(offline: None, omitted: str) -> None:
    """指定了三个范围中的两个，仍不能省略第三个。"""
    from case_studies.utils.uncertainty import ENTIRE_REGISTRY, NO_CARRIER

    stated = {
        "prediction_hashes": ENTIRE_REGISTRY,
        "carrier": NO_CARRIER,
        "replace_all": False,
    }
    del stated[omitted]

    with pytest.raises(TypeError, match=omitted):
        paired_metrics.populate_paired_metrics(
            "unit_cs", _Explorer(), periods_per_year=252, verbose=False, **stated
        )
