"""A width of 0 asks for every candidate, at the allocation stage as at the signal stage.

`top_n_predictions.signal` is declared `0` in all nine shipped `setup.yaml` files, under the
comment "all signal predictions", and `_STAGE_DEFAULTS["signal"]` is 0 for the same reason. The
four signal-stage notebooks read it that way, each guarding its truncation with
`if TOP_N_PREDICTIONS > 0`.

One stage later the same number meant the opposite. `resolve_best_predictions` bound `top_n`
straight into a SQL `LIMIT`, where 0 returns no rows; `us_equities_panel` and `sp500_options`
passed it to `.head`, which is empty at 0; and `shortlist_signal_configurations` compared the
count it selected against the number asked for, so the only way to ask for every configuration
was to already know how many there were - the one thing the shortlist exists to compute.
Measured 2026-09-18 on cme_futures: a run at 999, meaning "all",
raised `signal population has 50 distinct configurations, expected 999`.

What each test holds:

- `top_n_cap` is the single reading of the number. 0 is no cap, a positive width is that cap,
  and a negative one raises rather than passing through - SQLite reads `LIMIT -1` as no limit,
  so a width that arithmetic produced would otherwise select everything by accident.
- both resolvers honour it on both coverage paths, because the raw path binds a SQL parameter
  and the canonical path calls `.head` in Python, and a fix to one leaves the other empty.
- a positive width the population cannot fill still raises. That is not the same request: a
  caller that asked for 20 and got 8 is looking at a degenerate population, and silently
  ranking the 8 would hide it. 999 is indistinguishable from that case, which is why the ask
  for everything needs its own spelling rather than a number large enough to be sure.
"""

from __future__ import annotations

import sqlite3
from unittest import mock

import pytest

from case_studies.cme_futures import research_workflow
from case_studies.research import BacktestResult
from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.registry import resolve_best_backtest_runs, resolve_best_predictions
from case_studies.utils.sweep_config import top_n_cap

# (prediction, family, config, sharpe)：四种不同配置，按 Sharpe 排名。
ROWS = [
    ("best", "gbm", "cfg_best", 4.0),
    ("second", "gbm", "cfg_second", 3.0),
    ("third", "linear", "cfg_third", 2.0),
    ("fourth", "linear", "cfg_fourth", 1.0),
]
EVERY_CONFIG = [row[0] for row in ROWS]


def _build_registry(case_dir) -> None:
    run_log = case_dir / "run_log"
    run_log.mkdir(parents=True)
    with sqlite3.connect(run_log / "registry.db") as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY,
                family TEXT,
                config_name TEXT,
                label TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY,
                training_hash TEXT,
                split TEXT,
                checkpoint_value REAL,
                checkpoint_kind TEXT
            );
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY,
                ic_mean REAL,
                ic_mean_daily REAL,
                ic_ci_lo REAL,
                ic_ci_hi REAL,
                ic_n_days REAL
            );
            CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL, ic_std REAL);
            CREATE TABLE backtest_runs (
                backtest_hash TEXT PRIMARY KEY,
                prediction_hash TEXT,
                spec_json TEXT,
                stage TEXT
            );
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY,
                sharpe REAL,
                cagr REAL,
                max_drawdown REAL,
                total_return REAL,
                volatility REAL,
                num_trades REAL
            );
            CREATE TABLE backtest_fold_metrics (
                backtest_hash TEXT,
                fold_id INTEGER,
                sharpe REAL
            );
            """
        )
        for prediction_hash, family, config, sharpe in ROWS:
            training_hash = f"train_{prediction_hash}"
            db.execute(
                "INSERT INTO training_runs VALUES (?, ?, ?, 'fwd_ret_5d')",
                (training_hash, family, config),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, ?, 'validation', 0, 'iteration')",
                (prediction_hash, training_hash),
            )
            # coverage 相同，因此完整性门槛会保留所有行；只有 width 会在此处筛选内容。
            db.execute(
                "INSERT INTO prediction_metrics VALUES (?, 0.1, 0.1, 0.0, 0.2, 4.0)",
                (prediction_hash,),
            )
            db.execute(
                """
                INSERT INTO backtest_runs VALUES (
                    ?, ?, '{"allocation":{"method":"score_weighted"}}', 'signal'
                )
                """,
                (f"bt_{prediction_hash}", prediction_hash),
            )
            db.execute(
                "INSERT INTO backtest_metrics VALUES (?, ?, 0.1, -0.1, 0.2, 0.1, 1)",
                (f"bt_{prediction_hash}", sharpe),
            )


@pytest.fixture
def case_dir(tmp_path):
    path = tmp_path / "case"
    _build_registry(path)
    return path


@pytest.fixture
def canonical_coverage(monkeypatch):
    """让 canonical coverage 路径走 Python 分支，并保留窗口中的所有行。"""
    monkeypatch.setattr(
        "case_studies.utils.registry.queries.canonical_coverage_days",
        lambda case_study, label, split, prediction_hash, case_dir: 4,
    )


def _predictions(case_dir, top_n, **kwargs) -> list[str]:
    selected = resolve_best_predictions(
        "test",
        "fwd_ret_5d",
        split="validation",
        stage="signal",
        top_n=top_n,
        case_dir=case_dir,
        **kwargs,
    )
    return selected["prediction_hash"].to_list()


def _backtest_runs(case_dir, top_n, **kwargs) -> list[str]:
    selected = resolve_best_backtest_runs(
        "test",
        "fwd_ret_5d",
        split="validation",
        stage="signal",
        top_n=top_n,
        case_dir=case_dir,
        **kwargs,
    )
    return selected["prediction_hash"].to_list()


def test_zero_is_the_only_spelling_that_means_every_candidate() -> None:
    assert top_n_cap(0) is None
    assert top_n_cap(10) == 10
    assert top_n_cap(1) == 1


def test_a_negative_width_raises_rather_than_meaning_all() -> None:
    # SQLite 会将 LIMIT -1 视为不设上限；直接传递该值会使 raw 路径选取全部内容，而 canonical 路径则返回无法识别的空结果。
    with pytest.raises(ValueError, match="0 .every candidate. or positive"):
        top_n_cap(-1)


def test_the_raw_prediction_resolver_returns_everything_at_zero(case_dir) -> None:
    assert _predictions(case_dir, 2) == ["best", "second"]
    assert _predictions(case_dir, 0) == EVERY_CONFIG


def test_the_canonical_prediction_resolver_returns_everything_at_zero(
    case_dir, canonical_coverage
) -> None:
    # 这是另一个独立的截断分支：raw 路径绑定 SQL LIMIT，此分支在 Python 中调用 .head；只修复其中一条路径，另一条在宽度为 0 时仍会返回空结果。
    assert _predictions(case_dir, 2, coverage_window="canonical") == ["best", "second"]
    assert _predictions(case_dir, 0, coverage_window="canonical") == EVERY_CONFIG


def test_the_raw_backtest_run_resolver_returns_everything_at_zero(case_dir) -> None:
    assert _backtest_runs(case_dir, 2) == ["best", "second"]
    assert _backtest_runs(case_dir, 0) == EVERY_CONFIG


def test_the_canonical_backtest_run_resolver_returns_everything_at_zero(
    case_dir, canonical_coverage
) -> None:
    assert _backtest_runs(case_dir, 2, coverage_window="canonical") == ["best", "second"]
    assert _backtest_runs(case_dir, 0, coverage_window="canonical") == EVERY_CONFIG


def test_a_width_larger_than_the_population_is_not_an_error_for_the_resolvers(case_dir) -> None:
    # resolvers 一直只做上限截断，并不保证返回请求数量。只有两个笔记本级检查会拒绝超出 population 的请求，这正是调用方最初使用 999 的原因。
    assert _predictions(case_dir, 999) == EVERY_CONFIG
    assert _backtest_runs(case_dir, 999) == EVERY_CONFIG


def _pool_of(monkeypatch, configs) -> None:
    """在 `shortlist_signal_configurations` 前设置已排名的 signal pool。

    函数自身的输入是两个模块级 reader，因此替换它们后，实际运行的仍是 selection 逻辑——而宽度参数正是控制这一逻辑的内容。
    每个 config 出现两次，并将最佳项排在前面，因为循环中的 `seen` 集合就是用来去重的；若 limit 统计的是结果数而非配置数，就会在遍历完整个 population 之前停止。
    """
    results = []
    for family, config_name in configs:
        for _ in range(2):
            result = mock.create_autospec(BacktestResult, instance=True)
            result.lineage.return_value = {
                "training_spec": {"family": family, "config_name": config_name}
            }
            results.append(result)
    monkeypatch.setattr(
        research_workflow, "stage_backtest_results", lambda *args, **kwargs: tuple(results)
    )
    monkeypatch.setattr(research_workflow, "rank_by_validation_sharpe", lambda study, pool: pool)


POPULATION = [("gbm", "a"), ("gbm", "b"), ("linear", "c"), ("linear", "d")]


def _shortlist(limit):
    return research_workflow.shortlist_signal_configurations(
        object(), label="fwd_ret_5d", limit=limit
    )


def test_the_shortlist_takes_every_configuration_at_zero(monkeypatch) -> None:
    _pool_of(monkeypatch, POPULATION)

    assert len(_shortlist(0)) == len(POPULATION)


def test_the_shortlist_still_holds_a_positive_width_to_its_promise(monkeypatch) -> None:
    _pool_of(monkeypatch, POPULATION)

    assert len(_shortlist(2)) == 2
    # 请求数量超过 population 的容量时，它与退化的 population 无法区分，因此仍应拒绝；调用方若要选择全部内容，应使用 `0`。
    with pytest.raises(ValueError, match="4 distinct configurations, expected 999"):
        _shortlist(999)


def test_the_shortlist_refuses_an_empty_population_at_zero(monkeypatch) -> None:
    # “全部”并不意味着可以在没有内容时继续运行：没有已注册配置表示上游笔记本尚未运行；shortlist 后的每个单元格都会在空选择上空转，却仍报告运行成功。
    _pool_of(monkeypatch, [])

    with pytest.raises(ValueError, match="no distinct configurations"):
        _shortlist(0)


def test_the_explorer_returns_every_backtest_at_zero(case_dir) -> None:
    """`BacktestExplorer.best` 曾使用 sentinel 掩盖这一缺陷。

    过去要统计完整 cohort，就必须请求一百万行——即“超过任一 cohort 实际包含的行数，而不是不设上限”，因为 0 会截断为零行。
    `deflated_sharpe` 会以这种方式读取其作用范围内的 cohort；若 cohort 大于 sentinel，结果会被静默少计，而不会拒绝请求。
    """
    explorer = BacktestExplorer("test", case_dir=case_dir)

    assert explorer.best(stage="signal", top_n=2)["prediction_hash"].to_list() == [
        "best",
        "second",
    ]
    assert explorer.best(stage="signal", top_n=0)["prediction_hash"].to_list() == EVERY_CONFIG
