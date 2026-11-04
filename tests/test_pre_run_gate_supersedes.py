"""运行前门控必须检查本次运行将要写入的注册表；若注册表不存在，也须明确报告。

`check_supersedes_declarations` 此前使用检查器自己的默认制品根目录 `~/ml4t/artifacts/case_studies`；标准检出中的 gitignore `run_log/` 符号链接只会指向该位置。设置 `ML4T_OUTPUT_DIR` 后——测试套件和所有重定向运行都会如此设置——检查器读取的注册表就与运行实际写入的注册表不同；若默认位置没有注册表，它就完全不会检查任何注册表。后一种情况代价更大：`check_case_study` 会将注册表缺失记为 `no-registry` 发现项，而非 `stale`；因此门控对一次从未执行的检查仍报告“没有失效声明”。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scripts import pre_run_gate

_SCHEMA = """
CREATE TABLE causal_runs (
    causal_hash TEXT PRIMARY KEY,
    label TEXT,
    spec_json TEXT,
    supersedes_hash TEXT
);
CREATE TABLE official_populations (
    population_hash TEXT PRIMARY KEY,
    name TEXT,
    member_kind TEXT,
    snapshot_json TEXT,
    supersedes_hash TEXT,
    created_at TEXT
);
"""

CASE_STUDY = "redirected_case_study"
NOTEBOOK = "06_linear"


def _registry(root: Path, generations: list[tuple[str, str, str | None]]) -> None:
    """`generations` 为 (hash, name, supersedes_hash)，按从旧到新的顺序排列。"""
    run_log = root / CASE_STUDY / "run_log"
    run_log.mkdir(parents=True)
    db = sqlite3.connect(run_log / "registry.db")
    db.executescript(_SCHEMA)
    db.executemany(
        "INSERT INTO official_populations VALUES (?, ?, 'prediction', '{}', ?, '2026-01-01')",
        generations,
    )
    db.commit()
    db.close()


def _notebook(repo: Path, declared: str) -> None:
    directory = repo / "case_studies" / CASE_STUDY
    directory.mkdir(parents=True)
    (directory / f"{NOTEBOOK}.py").write_text(
        '# %% tags=["parameters"]\n'
        f'SUPERSEDES_POPULATION: str = "{declared}"\n'
        "\n# %%\n"
        'population_name = POPULATION_NAME or "universe"\n'
    )


@pytest.fixture
def redirected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    repo, artifacts = tmp_path / "repo", tmp_path / "artifacts"
    (repo / "case_studies").mkdir(parents=True)
    artifacts.mkdir()
    monkeypatch.setattr(pre_run_gate, "REPO_ROOT", repo)
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(artifacts))
    return repo, artifacts


def _run(case_study: str = CASE_STUDY, notebook: str | None = NOTEBOOK):
    report = pre_run_gate.Report(case_study=case_study, family="linear", label="fwd_1d")
    pre_run_gate.check_supersedes_declarations(report, case_study, notebook)
    assert len(report.checks) == 1
    return report.checks[0]


def test_a_stale_literal_in_the_redirected_registry_is_found(redirected):
    """`gen1` 早于当前版本两个代次，因此当前头部已不再提供它。该链仅存在于重定向后的注册表中，默认制品根目录无法看到它。"""
    repo, artifacts = redirected
    _registry(
        artifacts,
        [
            ("gen1", "universe", None),
            ("gen2", "universe", "gen1"),
            ("gen3", "universe", "gen2"),
        ],
    )
    _notebook(repo, declared="gen1")

    check = _run()

    assert not check.passed
    assert "gen1" in check.detail


def test_a_live_literal_in_the_redirected_registry_passes(redirected):
    """对照情况：声明指向当前头部时，同一套连接逻辑应报告通过。"""
    repo, artifacts = redirected
    _registry(
        artifacts,
        [
            ("gen1", "universe", None),
            ("gen2", "universe", "gen1"),
            ("gen3", "universe", "gen2"),
        ],
    )
    _notebook(repo, declared="gen3")

    check = _run()

    assert check.passed
    assert "no refused declaration" in check.detail


def test_a_literal_one_generation_behind_the_head_is_refused(redirected):
    """此门控过去会错误报告通过的情况，也是曾导致重新拟合的情况。

    `population_supersedes` 会将声明的哈希与 `current.supersedes` 匹配，因此落后一个代次的哈希仍可解析；但随后 `create` 会拒绝它，因为只接受当前末端版本。此前只读取 `is_stale` 时，此状态下的所有声明都会通过：2026-09-11 的数据集中 48 项声明有 19 项属于此情况，其中包括 `us_equities_panel/06_linear` 中的两项；它们刚刚导致 78 分钟的冷启动拟合。
    """
    repo, artifacts = redirected
    _registry(
        artifacts,
        [
            ("gen1", "universe", None),
            ("gen2", "universe", "gen1"),
            ("gen3", "universe", "gen2"),
        ],
    )
    _notebook(repo, declared="gen2")

    check = _run()

    assert not check.passed
    assert "gen2" in check.detail
    assert "'live'" in check.detail, "the repair has to be the sentinel, not the moving head"


def test_no_registry_is_reported_rather_than_passed(redirected):
    """检查器没有任何可读取内容时，不得报告未经验证的通过状态。"""
    repo, artifacts = redirected
    _notebook(repo, declared="gen1")

    check = _run()

    assert not check.passed
    assert "no registry" in check.detail
