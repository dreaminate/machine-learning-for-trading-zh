"""跨案例研究的成本曲线必须说明每个案例研究为何被排除。

`load_carrier_cost_curves` 过去用一个裸 `continue` 处理四种不同问题，因此，不在 `20_strategy_synthesis/06_cost_survival` 中的案例研究不会留下任何原因记录。曾有三个案例同时缺失，各有不同原因；查明具体情况需要手写查询每个 registry。这些测试要求 loader 报告它已经知道的原因，并通过选择规则解析每个 carrier，而不是粘贴一个 hash。
"""

from __future__ import annotations

import ast
import json
import re
import sqlite3
from pathlib import Path

import pytest

from case_studies.utils import analytics
from case_studies.utils.analytics import load_carrier_cost_curves

CARRIER_BACKTEST = "carrier_val_backtest"
CARRIER_TRAINING = "carrier_training"


def _spec(method: str, *, commission_bps: float = 0.0) -> str:
    """描述一种交易 scheme 和一个成本水平的 canonical 回测 spec。"""
    return json.dumps(
        {
            "version": 2,
            "strategy": {"signal": {"method": method, "top_k": 10}, "allocation": None},
            "backtest_config": {
                "commission": {"rate": commission_bps / 10_000.0},
                "slippage": {"rate": 0.0},
            },
        }
    )


def _registry(
    path: Path,
    *,
    carrier_method: str = "slot_persistent_signal_exit",
    sweep_method: str | None = None,
    cost_levels: tuple[float, ...] = (0.0, 5.0, 10.0),
    carrier_backtest_row: bool = True,
) -> None:
    """包含一个 carrier backtest 及其旁边可选成本扫描的 registry。

    `sweep_method` 为 None 时完全不注册成本扫描；传入方法名称后，则会按每个成本水平注册一条运行该 scheme 的 cost-sensitivity backtest。
    这里只创建 loader 会读取的列，因为 fixture 若完整复制 production schema，就等于重新实现 loader。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (training_hash TEXT PRIMARY KEY, label TEXT);
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT
            );
            CREATE TABLE backtest_runs (
                backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, stage TEXT,
                spec_json TEXT
            );
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY, sharpe REAL, total_return REAL,
                max_drawdown REAL
            );
            """
        )
        db.execute("INSERT INTO training_runs VALUES (?, 'fwd_ret_1d')", (CARRIER_TRAINING,))
        db.execute(
            "INSERT INTO prediction_sets VALUES ('carrier_pred', ?, 'validation')",
            (CARRIER_TRAINING,),
        )
        if carrier_backtest_row:
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, 'carrier_pred', 'signal', ?)",
                (CARRIER_BACKTEST, _spec(carrier_method)),
            )
            db.execute(
                "INSERT INTO backtest_metrics VALUES (?, 1.5, 0.2, -0.1)", (CARRIER_BACKTEST,)
            )
        if sweep_method is not None:
            for level in cost_levels:
                db.execute(
                    "INSERT INTO backtest_runs VALUES (?, 'carrier_pred', 'cost_sensitivity', ?)",
                    (f"cost_{level}", _spec(sweep_method, commission_bps=level)),
                )
                db.execute(
                    "INSERT INTO backtest_metrics VALUES (?, ?, 0.1, -0.2)",
                    (f"cost_{level}", 1.5 - level / 20.0),
                )


@pytest.fixture
def case_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """一个有独立 registry、且能解析出已知 carrier 的 fixture 案例研究。

    测试会替换 resolver，而不替换输入，因为要检查的是 loader 如何处理交给它的 carrier，而不是挑选 carrier 的排名逻辑。
    """
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    from case_studies.utils import strategy_analysis

    monkeypatch.setattr(
        strategy_analysis,
        "resolve_canonical_rank1_lineage",
        lambda cs, **kwargs: {
            "training_hash": CARRIER_TRAINING,
            "val_backtest_hash": CARRIER_BACKTEST,
            "family": "gbm",
            "config_name": "default",
            "label": "fwd_ret_1d",
        },
    )
    return "fixture_case_study"


def _only_exclusion(case_study: str) -> dict[str, str]:
    result = load_carrier_cost_curves([case_study])
    assert result.curves.is_empty()
    assert result.exclusions.height == 1
    return result.exclusions.row(0, named=True)


def test_an_absent_registry_is_reported_rather_than_skipped(case_study: str) -> None:
    row = _only_exclusion(case_study)
    assert row["reason"] == "no registry"
    # 记录它检查的路径，读者才能区分 registry 缺失与进程把路径解析到了其他位置。
    # `_cs_dir` 会在 checkout 中回退；
    # 条件是 `ML4T_OUTPUT_DIR` 下没有该案例研究的 registry，
    # 这正是需要向读者明确展示的回退路径。
    assert row["detail"].endswith(f"{case_study}/run_log/registry.db does not exist")


def test_a_carrier_that_does_not_resolve_carries_the_failure_into_the_reason(
    case_study: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _registry(tmp_path / case_study / "run_log" / "registry.db", sweep_method=None)
    from case_studies.utils import strategy_analysis

    def _raise(cs: str, **kwargs: object) -> dict[str, str]:
        raise RuntimeError("the field was ruined")

    monkeypatch.setattr(strategy_analysis, "resolve_canonical_rank1_lineage", _raise)

    row = _only_exclusion(case_study)
    assert row["reason"] == "carrier does not resolve"
    assert "RuntimeError" in row["detail"]
    assert "the field was ruined" in row["detail"]


def test_a_carrier_whose_validation_backtest_is_gone_says_which_hash_was_looked_up(
    case_study: str, tmp_path: Path
) -> None:
    _registry(
        tmp_path / case_study / "run_log" / "registry.db",
        sweep_method=None,
        carrier_backtest_row=False,
    )
    row = _only_exclusion(case_study)
    assert row["reason"] == "carrier has no validation backtest row"
    assert CARRIER_BACKTEST in row["detail"]


def test_a_lineage_with_no_cost_sweep_names_the_carrier_it_looked_for(
    case_study: str, tmp_path: Path
) -> None:
    _registry(tmp_path / case_study / "run_log" / "registry.db", sweep_method=None)
    row = _only_exclusion(case_study)
    assert row["reason"] == "no cost sweep on the carrier's lineage"
    assert CARRIER_TRAINING in row["detail"]
    assert "gbm/default on fwd_ret_1d" in row["detail"]


def test_a_sweep_on_another_strategy_is_distinguished_from_no_sweep_at_all(
    case_study: str, tmp_path: Path
) -> None:
    """本文件存在的目的，就是区分这两种情况。

    carrier 的 lineage 若在另一种交易 scheme 下进行了扫描，与从未扫描过的 lineage，都会从图表中缺席，但这代表不同问题：
    前者的扫描针对了错误策略，后者则根本没有运行扫描。NASDAQ-100 和 ETFs 各自遇到过其中一种情况，本章却无法区分。
    """
    _registry(
        tmp_path / case_study / "run_log" / "registry.db",
        carrier_method="slot_persistent_signal_exit",
        sweep_method="equal_weight_top_k",
    )
    row = _only_exclusion(case_study)
    assert row["reason"] == "cost sweep is on a different strategy"
    assert "3 cost_sensitivity backtests" in row["detail"]
    assert "slot_persistent_signal_exit" in row["detail"]


def test_a_carrier_with_its_own_sweep_draws_a_curve_and_is_not_excluded(
    case_study: str, tmp_path: Path
) -> None:
    _registry(
        tmp_path / case_study / "run_log" / "registry.db",
        carrier_method="slot_persistent_signal_exit",
        sweep_method="slot_persistent_signal_exit",
    )
    result = load_carrier_cost_curves([case_study])
    assert result.exclusions.is_empty()
    assert result.curves.height == 3
    assert sorted(result.curves["cost_bps"].to_list()) == [0.0, 5.0, 10.0]


def test_every_case_study_asked_for_is_either_drawn_or_explained(
    case_study: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """这项不变量让缺失状态可以被解释，而不是靠猜测。

    若某个案例研究既不在任一 frame 中，说明它被一个不报告任何信息的检查删除；该 loader 之前正是这种状态。
    """
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    drawn = "drawn_case_study"
    _registry(
        tmp_path / drawn / "run_log" / "registry.db",
        carrier_method="slot_persistent_signal_exit",
        sweep_method="slot_persistent_signal_exit",
    )
    _registry(
        tmp_path / case_study / "run_log" / "registry.db",
        carrier_method="slot_persistent_signal_exit",
        sweep_method="equal_weight_top_k",
    )
    asked = [case_study, drawn, "case_study_with_no_registry"]
    result = load_carrier_cost_curves(asked)

    accounted = set(result.curves["case_study"].to_list()) | set(
        result.exclusions["case_study"].to_list()
    )
    assert accounted == set(asked)
    assert not (
        set(result.curves["case_study"].to_list()) & set(result.exclusions["case_study"].to_list())
    )


def test_the_loader_resolves_every_carrier_and_names_none_of_them() -> None:
    """loader 不应针对特定案例研究特殊处理，也不应在内部粘贴 lineage。

    `_NASDAQ_ENSEMBLE_TRAINING_HASH = "a9f04b886b9a"` 曾放在该函数旁，使一个案例研究绕过 resolver。2026-09-05 的 registry 重置替换了该值所指的 lineage，
    于是这个字面量匹配到零行，NASDAQ-100 也就悄然从图表中消失。hash 标识的是 lineage，而非规则，因此下次重建还会再次使它失效；
    此处的守卫针对的是这种写法，而非某个具体值。
    """
    source = Path(analytics.__file__).read_text()
    tree = ast.parse(source)
    loader = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "load_carrier_cost_curves"
    )

    # 必须扫描整个模块，因为两个失效字面量是模块级常量，
    # loader 会按名称引用它们。只扫描函数体会得到通过结果，
    # 即使固定值就在函数上方十行处。
    hex_literals = sorted(
        {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and re.fullmatch(r"[0-9a-f]{8,}", node.value)
        }
    )
    assert hex_literals == [], (
        f"case_studies/utils/analytics.py carries the literals {hex_literals}; a "
        "registry identity belongs to the resolver, which is re-read every run"
    )

    known_case_studies = set(analytics.CASE_STUDY_IDS)
    named = [
        node.value
        for node in ast.walk(loader)
        if isinstance(node, ast.Constant) and node.value in known_case_studies
    ]
    assert named == [], (
        f"load_carrier_cost_curves special-cases {named}; every case study resolves "
        "its carrier through the same rule"
    )


def test_a_load_that_draws_nothing_still_carries_the_reasons(case_study: str) -> None:
    """所有案例都被排除的情况；没有 registry 的干净 clone 就会遇到这种情形。

    没有曲线加载时，`06_cost_survival` 会拒绝继续；过去拒绝信息只说没找到结果，原因则打印在后续一行，实际不会执行。
    这些原因才是诊断信息，而且 loader 已经确定了每一项，因此应包含在错误消息中。notebook 会使用 `exclusion_lines` 构造异常。
    """
    loaded = load_carrier_cost_curves([case_study])
    assert loaded.curves.is_empty()
    lines = loaded.exclusion_lines()
    assert len(lines) == 1
    assert lines[0].startswith("  no curve for ")
    assert "no registry" in lines[0]

    # 按 notebook 的结构构造错误消息。若拒绝消息写明失败却丢掉原因，
    # 就是缺陷；本断言检查原因仍会保留。
    refusal = "\n".join(
        ["No Ch18 cost-sensitivity backtests found for any deployed carrier", *lines]
    )
    assert "no registry" in refusal
    assert refusal.count("\n") == 1


def test_exclusion_lines_is_empty_when_every_case_study_drew_a_curve(
    case_study: str, tmp_path: Path
) -> None:
    """负向对照：没有任何案例被排除，就没有原因可报告，也不应凭空生成一行。"""
    _registry(
        tmp_path / case_study / "run_log" / "registry.db",
        carrier_method="slot_persistent_signal_exit",
        sweep_method="slot_persistent_signal_exit",
    )
    loaded = load_carrier_cost_curves([case_study])
    assert loaded.curves.height == 3
    assert loaded.exclusion_lines() == []
