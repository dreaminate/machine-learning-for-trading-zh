"""每条已登记配对指标记录采用哪种配对形态计算。

必须向 ``compute_paired_uncertainty`` 指明 challenger 开头的一段持平期是首次信号前的预热，还是 challenger 主动选择持有的仓位；因为二者在收益序列中无法区分，但应采用不同的裁剪方式。

**`paired_metrics` 生成的每组配对都采用默认的独立序列形态**，包括三种阶段转换。这并不是说阶段转换不能构成 overlay 关系，而是因为此处没有建立 overlay 规则所需的两个前提。``champion_lineage`` 会分别选择每个阶段 Sharpe 最高的回测，它们只共享 prediction hash，因此相邻记录并不能证明是父子关系。此外，这些阶段的 challenger 可能存在真实预热期，例如 ``conformal_weighted`` 只保留基于先前数据校准的时间戳。``17_risk_management`` 和 ``18_strategy_analysis`` 则采用 overlay 形态，因为在这两个流程中，overlay 是按构造与其自身的无 overlay 承载配置配对，而非通过 Sharpe 最高值查询得到。

若这里出错，属于调用连接缺陷，而非数学计算缺陷：数值在错误规则下依然算得正确，且记录会正常登记。前面的测试固定验证 ``_populate_pair`` 的行为；最后一项则直接运行 ``populate_paired_metrics``，因为由测试手动传入标记无法检验生产函数实际选择的形态。

生产函数会将未裁剪的配对数据交给自助法，再从其结果中读取样本大小，而非先行裁剪后再传入。因此，登记的样本大小始终与自助法实际处理的大小一致。目前两种规则重复应用一次后结果相同；直接传递数据的目的，是不依赖这一性质。下方检查的是自助法实际收到的内容，而非生产函数自行测量的值。
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from case_studies.utils import paired_metrics
from case_studies.utils.uncertainty import (
    ENTIRE_REGISTRY,
    NO_CARRIER,
    STAGE_SEQUENCE,
    joint_returns,
)


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """记录对自助法的每次调用，并将注册表排除在测试之外。"""
    calls: list[dict] = []
    real = paired_metrics.compute_paired_uncertainty

    def spy(challenger, baseline, **kwargs):
        calls.append(
            {
                "challenger": np.asarray(challenger, dtype=np.float64),
                "baseline": np.asarray(baseline, dtype=np.float64),
                "overlay": kwargs.get("challenger_overlays_baseline", False),
            }
        )
        return real(challenger, baseline, **kwargs)

    monkeypatch.setattr(paired_metrics, "compute_paired_uncertainty", spy)
    monkeypatch.setattr(paired_metrics, "register_paired_metrics", lambda *a, **k: None)
    return calls


def _returns(values: list[float]) -> pl.DataFrame:
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "timestamp": [start + timedelta(days=i) for i in range(len(values))],
            "ret": values,
        }
    )


def _pair() -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(5)
    baseline = rng.normal(0.0005, 0.01, size=40)
    challenger = baseline + rng.normal(0.0, 0.002, size=40)
    challenger[:6] = 0.0
    return _returns(list(challenger)), _returns(list(baseline))


def test_a_benchmark_pair_drops_the_challengers_leading_flat_run(captured: list[dict]) -> None:
    """默认形态：独立策略不会因预热期而被扣除样本。"""
    challenger, baseline = _pair()

    row = paired_metrics._populate_pair(
        "unit_cs",
        "chal",
        "bench",
        "equal_weight",
        challenger,
        baseline,
        252,
        "fwd_ret_5d",
    )

    assert len(captured) == 1
    assert captured[0]["overlay"] is False
    # 自助法会收到全部 40 个对齐时段并裁剪一次；challenger 在首次发出信号前缺席的 6 个时段不会进入报告的样本。
    assert captured[0]["challenger"].size == 40
    assert row["n_overlap"] == 34


def test_a_stage_transition_keeps_the_sessions_the_challenger_sat_out(
    captured: list[dict],
) -> None:
    """基于基准构建的 challenger 从基准的首个交易时段开始就处于有效状态。"""
    challenger, baseline = _pair()

    row = paired_metrics._populate_pair(
        "unit_cs",
        "chal",
        "bench",
        "cost_sensitivity_leader",
        challenger,
        baseline,
        252,
        "fwd_ret_5d",
        challenger_overlays_baseline=True,
    )

    assert len(captured) == 1
    assert captured[0]["overlay"] is True
    assert captured[0]["challenger"].size == 40
    assert row["n_overlap"] == 40


def test_the_two_shapes_do_not_agree_on_the_difference(captured: list[dict]) -> None:
    """若两种形态结果相同，就不需要该标记，也不需要本组测试。"""
    challenger, baseline = _pair()
    rows = [
        paired_metrics._populate_pair(
            "unit_cs",
            "chal",
            "bench",
            kind,
            challenger,
            baseline,
            252,
            "fwd_ret_5d",
            challenger_overlays_baseline=overlay,
        )
        for kind, overlay in (("equal_weight", False), ("cost_sensitivity_leader", True))
    ]

    assert all("skip" not in row for row in rows)
    assert rows[0]["sharpe_diff"] != rows[1]["sharpe_diff"]


class _Explorer:
    """最小化的 `BacktestExplorer` 替代对象：每个阶段包含一个 leader 和一条沿袭记录。"""

    def __init__(self, stages=STAGE_SEQUENCE):
        self._stages = tuple(stages)

    def best(self, **kwargs):
        return pl.DataFrame(
            {
                "backtest_hash": ["bt_leader"],
                "prediction_hash": ["pred_leader"],
                "label": ["fwd_ret_5d"],
                "sharpe": [1.0],
            }
        )

    def champion_lineage(self, prediction_hash):
        # 每条记录都会携带从起始阶段到自身阶段（含自身）的区块，因此构成递进链。若没有真实区块，生产函数的递进门控会比较两个空字典，无论规则是什么都会通过。
        blocks = {
            "signal": {"signal": {"method": "top_k"}},
            "allocation": {"allocation": {"method": "risk_parity"}},
            "risk_overlay": {"risk": {"name": "trailing_5pct"}},
            "cost_sensitivity": {"costs": {"commission_bps": 5}},
        }
        lineage = {}
        carried: dict = {}
        for stage in STAGE_SEQUENCE:
            carried = {**carried, **blocks[stage]}
            if stage in self._stages:
                lineage[stage] = {
                    "backtest_hash": f"bt_{stage}",
                    "_strategy": dict(carried),
                }
        return lineage


def test_the_producer_gives_every_stage_transition_the_default_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 `populate_paired_metrics` 自身的选择，而非调用方手动传入的参数。

    有一个提交曾为三种阶段转换传入 `challenger_overlays_baseline=True`，但其前提并不受 `champion_lineage` 支持。回退该改动时没有测试失败，因为当时所有测试都直接向 `_populate_pair` 传递该标记，因此回退所涉及的调用连接两种方向都没有覆盖。本测试会驱动生产函数，并从其调用中读取该标记。
    """
    seen: list[tuple[str, bool]] = []

    def spy(*args, **kwargs):
        seen.append((args[3], kwargs.get("challenger_overlays_baseline", False)))
        return {"kind": args[3]}

    monkeypatch.setattr(paired_metrics, "_populate_pair", spy)
    monkeypatch.setattr(paired_metrics, "_aligned_returns", lambda cs, h: _returns([0.001] * 60))
    monkeypatch.setattr(paired_metrics, "_val_rank1_carrier", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_holdout_lineage_for", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_benchmark_returns_from_artifact", lambda *a, **k: None)

    # `unit_cs` 是合成案例，没有 config/setup.yaml，因此需在此指定年化因子。若未传入，`populate_paired_metrics` 会读取案例自身的声明；本测试关注配对形态，而非尺度。
    paired_metrics.populate_paired_metrics(
        "unit_cs",
        _Explorer(),
        periods_per_year=252,
        verbose=False,
        carrier=NO_CARRIER,
        prediction_hashes=ENTIRE_REGISTRY,
        replace_all=False,
    )

    # 每对相邻阶段构成一次转换，且都不采用 overlay 形态。根据 STAGE_SEQUENCE 推导，而非手动列出，避免阶段重排后因列表与自身一致而错误通过。
    expected = {f"{prev}_leader": False for prev in STAGE_SEQUENCE[:-1]}
    assert {kind: overlay for kind, overlay in seen if kind in expected} == expected


def test_the_producer_skips_a_stage_the_case_study_has_not_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """配对针对连续的*已存在*阶段，因此缺少中间阶段时只少一个转换。

    尚未运行风险阶段的案例研究仍会得到从资产配置到成本阶段的比较结果。若依据固定列表配对，就会丢失两个转换，而非跨过缺失阶段连接两端。
    """
    seen: list[tuple[str, bool]] = []

    def spy(*args, **kwargs):
        seen.append((args[3], kwargs.get("challenger_overlays_baseline", False)))
        return {"kind": args[3]}

    monkeypatch.setattr(paired_metrics, "_populate_pair", spy)
    monkeypatch.setattr(paired_metrics, "_aligned_returns", lambda cs, h: _returns([0.001] * 60))
    monkeypatch.setattr(paired_metrics, "_val_rank1_carrier", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_holdout_lineage_for", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_benchmark_returns_from_artifact", lambda *a, **k: None)

    explorer = _Explorer(("signal", "allocation", "cost_sensitivity"))
    paired_metrics.populate_paired_metrics(
        "unit_cs",
        explorer,
        periods_per_year=252,
        verbose=False,
        carrier=NO_CARRIER,
        prediction_hashes=ENTIRE_REGISTRY,
        replace_all=False,
    )

    kinds = [kind for kind, _ in seen if kind.endswith("_leader")]
    assert "allocation_leader" in kinds
    assert "risk_overlay_leader" not in kinds


def test_the_producer_reports_the_sample_the_bootstrap_ran_on(captured: list[dict]) -> None:
    """生产函数登记的样本大小必须与自助法实际处理的大小一致。

    生产函数会测量裁剪结果，但传给 `compute_paired_uncertainty` 的仍是未裁剪配对，由其自身再裁剪一次。若先行裁剪再传入，一旦任一规则重复应用后不再保持相同结果，这两个数值就会出现偏差；此时登记的 `n_overlap` 就会对应一个实际并未使用的样本。下方这组配对最容易暴露两种规则的差异：challenger 晚三个时段开始，且基准在其首个时段收益持平。
    """
    rng = np.random.default_rng(11)
    baseline = list(rng.normal(0.0005, 0.01, size=30))
    challenger = list(rng.normal(0.0005, 0.01, size=30))
    challenger[:3] = [0.0, 0.0, 0.0]
    baseline[3] = 0.0

    row = paired_metrics._populate_pair(
        "unit_cs",
        "chal",
        "bench",
        "equal_weight",
        _returns(challenger),
        _returns(baseline),
        252,
        "fwd_ret_5d",
    )

    assert captured[0]["challenger"].size == 30
    assert row["n_overlap"] == 26
    # 生产函数报告的样本量就是自助法实际使用的样本量，而非在二次裁剪前测得的较大样本量。
    used, _ = joint_returns(captured[0]["challenger"], captured[0]["baseline"])
    assert used.size == row["n_overlap"]


def test_the_producer_will_not_pair_two_stages_that_branched_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """etfs 案例：成本阶段复制的是资产配置承载配置，而非选定的 overlay。

    `champion_lineage` 会分别选择每个阶段中回测结果最好的配置，因此上述两条记录是同级关系。若将二者差值记作交易成本，就会把全部风险 overlay 错算为交易成本。
    """
    seen: list[tuple[str, bool]] = []

    def spy(*args, **kwargs):
        seen.append((args[3], kwargs.get("challenger_overlays_baseline", False)))
        return {"kind": args[3]}

    monkeypatch.setattr(paired_metrics, "_populate_pair", spy)
    monkeypatch.setattr(paired_metrics, "_aligned_returns", lambda cs, h: _returns([0.001] * 60))
    monkeypatch.setattr(paired_metrics, "_val_rank1_carrier", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_holdout_lineage_for", lambda *a, **k: None)
    monkeypatch.setattr(paired_metrics, "_benchmark_returns_from_artifact", lambda *a, **k: None)

    class _Sibling(_Explorer):
        def champion_lineage(self, prediction_hash):
            lineage = super().champion_lineage(prediction_hash)
            # 成本阶段从资产配置阶段分支而来，并未经过 overlay。
            lineage["cost_sensitivity"]["_strategy"].pop("risk")
            return lineage

    paired_metrics.populate_paired_metrics(
        "unit_cs",
        _Sibling(),
        periods_per_year=252,
        verbose=False,
        carrier=NO_CARRIER,
        prediction_hashes=ENTIRE_REGISTRY,
        replace_all=False,
    )

    kinds = [kind for kind, _ in seen if kind.endswith("_leader")]
    assert "allocation_leader" in kinds
    assert "risk_overlay_leader" not in kinds
