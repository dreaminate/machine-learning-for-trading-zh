"""夹具 seed 必须确保输出目录中只留下夹具本身。

CI 每次都会将测试数据仓库检出到干净容器中。某条流水线会在已有的 ML4T_OUTPUT_DIR 中重新运行，因此 seed 遗留的任何内容都会导致
相同代码在 CI 与该流水线中测得不同结果。
"""

from pathlib import Path

from tests.conftest import SEEDED_SUBDIRS, seed_case_study_intermediates


def _fixture(root: Path, **subdirs: str) -> Path:
    src = root / "etfs"
    for name, content in subdirs.items():
        (src / name).mkdir(parents=True, exist_ok=True)
        (src / name / f"{name}.txt").write_text(content, encoding="utf-8")
    src.mkdir(parents=True, exist_ok=True)
    (src / "eligibility.csv").write_text("symbol\nSPY\n", encoding="utf-8")
    return src


def test_seed_replaces_a_registry_left_by_a_previous_run(tmp_path: Path) -> None:
    """关键文件是 run_log/registry.db：上一次运行的注册表包含它登记的所有 training run、prediction set 和 backtest，
    笔记本随后会解析夹具中不存在的身份。"""
    src = _fixture(tmp_path / "intermediates", run_log="fixture registry")
    dst = tmp_path / "out" / "etfs"
    (dst / "run_log").mkdir(parents=True)
    (dst / "run_log" / "run_log.txt").write_text("previous run registry", encoding="utf-8")

    seed_case_study_intermediates(src, dst)

    assert (dst / "run_log" / "run_log.txt").read_text(encoding="utf-8") == "fixture registry"


def test_seed_removes_a_subdir_the_fixture_no_longer_ships(tmp_path: Path) -> None:
    """没有源目录可供覆盖，因此其中的残留会在后续每次运行中继续存在，并被当作夹具数据读取。"""
    src = _fixture(tmp_path / "intermediates", labels="fixture labels")
    dst = tmp_path / "out" / "etfs"
    (dst / "results").mkdir(parents=True)
    (dst / "results" / "stale.json").write_text("{}", encoding="utf-8")

    seed_case_study_intermediates(src, dst)

    assert not (dst / "results").exists()
    assert (dst / "labels" / "labels.txt").read_text(encoding="utf-8") == "fixture labels"


def test_seed_refreshes_top_level_files(tmp_path: Path) -> None:
    src = _fixture(tmp_path / "intermediates", labels="fixture labels")
    dst = tmp_path / "out" / "etfs"
    dst.mkdir(parents=True)
    (dst / "eligibility.csv").write_text("symbol\nSTALE\n", encoding="utf-8")

    seed_case_study_intermediates(src, dst)

    assert (dst / "eligibility.csv").read_text(encoding="utf-8") == "symbol\nSPY\n"


def test_seed_is_idempotent(tmp_path: Path) -> None:
    src = _fixture(tmp_path / "intermediates", run_log="fixture registry", labels="fixture labels")
    dst = tmp_path / "out" / "etfs"

    seed_case_study_intermediates(src, dst)
    first = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*"))
    seed_case_study_intermediates(src, dst)

    assert sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*")) == first
    assert (dst / "run_log" / "run_log.txt").read_text(encoding="utf-8") == "fixture registry"


def test_every_seeded_subdir_is_reset(tmp_path: Path) -> None:
    """无论清单包含哪些目录，seed 后都不能残留其中任何目录的旧副本。"""
    src = _fixture(tmp_path / "intermediates")
    dst = tmp_path / "out" / "etfs"
    for name in SEEDED_SUBDIRS:
        (dst / name).mkdir(parents=True)
        (dst / name / "stale").write_text("x", encoding="utf-8")

    seed_case_study_intermediates(src, dst)

    assert [name for name in SEEDED_SUBDIRS if (dst / name).exists()] == []
