"""utils/paths.py 的测试：章节与案例研究路径解析。

固定验证 ML4T_OUTPUT_DIR（测试隔离环境变量）的重定向语义，以及章节/策略注册表的输入校验。该重定向行为至关重要：每个案例研究的流程笔记本都依赖它，以避免测试期间覆盖生产制品。
"""

from __future__ import annotations

import sqlite3
import stat
from contextlib import closing
from pathlib import Path

import pytest

from utils.paths import (
    CHAPTERS,
    REPO_ROOT,
    STRATEGY_IDS,
    display_path,
    get_case_study_dir,
    get_chapter_dir,
    get_output_dir,
    registry_readonly_uri,
    require_chapter_inputs,
)

# -----------------------------------------------------------------------------
# display_path
# -----------------------------------------------------------------------------


def test_display_path_makes_repository_path_relative() -> None:
    assert display_path(REPO_ROOT / "case_studies" / "etfs") == "case_studies/etfs"


def test_display_path_redacts_configured_output_root(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    path = tmp_path / "etfs" / "run_log" / "latent_factors.log"
    assert display_path(path) == "<ML4T_OUTPUT_DIR>/etfs/run_log/latent_factors.log"


def test_display_path_preserves_unrelated_and_relative_paths(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path / "output"))
    unrelated = tmp_path / "other" / "artifact.txt"

    assert display_path(unrelated) == str(unrelated)
    assert display_path("relative/artifact.txt") == "relative/artifact.txt"


def test_display_path_stays_relative_through_a_symlinked_subdirectory(
    tmp_path, monkeypatch
) -> None:
    """`--case-study` 工作树会通过符号链接访问制品存储中的 run_log/。

    若先解析路径再计算相对路径，就会沿链接跳出仓库，并将存储位置的绝对路径写入已提交的笔记本输出。
    """
    import utils.paths as paths

    fake_repo = tmp_path / "public-cs"
    (fake_repo / "case_studies" / "etfs").mkdir(parents=True)
    store = tmp_path / "artifacts" / "case_studies" / "etfs" / "run_log"
    store.mkdir(parents=True)
    (store / "registry.db").touch()
    (fake_repo / "case_studies" / "etfs" / "run_log").symlink_to(store)

    monkeypatch.setattr(paths, "REPO_ROOT", fake_repo.resolve())
    monkeypatch.setattr(paths, "_REPO_ROOT_AS_WRITTEN", fake_repo)

    assert (
        paths.display_path(fake_repo / "case_studies" / "etfs" / "run_log" / "registry.db")
        == "case_studies/etfs/run_log/registry.db"
    )


def test_chapters_registry_covers_1_through_27() -> None:
    """本书包含 27 章；注册表必须列出全部章节。"""
    assert set(CHAPTERS.keys()) == set(range(1, 28))


def test_chapter_directory_names_are_prefixed_by_number() -> None:
    """tests/pm_helpers 中的笔记本发现逻辑依赖 NN_ 前缀格式。"""
    for n, dirname in CHAPTERS.items():
        assert dirname.startswith(f"{n:02d}_"), f"chapter {n} dir {dirname!r} missing prefix"


def test_strategy_ids_match_case_studies_dir() -> None:
    """STRATEGY_IDS 应与磁盘上的 case_studies/<id>/ 目录保持一致（结构不变量）。"""
    cs_root = REPO_ROOT / "case_studies"
    on_disk = {
        p.name
        for p in cs_root.iterdir()
        if p.is_dir() and not p.name.startswith(("_", ".")) and p.name not in {"utils", "config"}
    }
    # STRATEGY_IDS 是强制遵循的注册表；on_disk 可以包含额外目录（ignored_subdirs），
    # 但每个已声明的 id 都必须在磁盘上存在。
    missing = STRATEGY_IDS - on_disk
    assert not missing, f"STRATEGY_IDS declare non-existent case studies: {missing}"


# -----------------------------------------------------------------------------
# get_chapter_dir
# -----------------------------------------------------------------------------


def test_get_chapter_dir_returns_absolute_path() -> None:
    path = get_chapter_dir(7)
    assert path.is_absolute()
    assert path.name == "07_defining_the_learning_task"


def test_get_chapter_dir_rejects_out_of_range() -> None:
    with pytest.raises(ValueError, match="Invalid chapter"):
        get_chapter_dir(99)


def test_get_chapter_dir_rejects_zero() -> None:
    with pytest.raises(ValueError, match="Invalid chapter"):
        get_chapter_dir(0)


# -----------------------------------------------------------------------------
# get_output_dir — test-mode redirection
# -----------------------------------------------------------------------------


def test_get_output_dir_production_path(tmp_path, monkeypatch) -> None:
    """未设置环境变量时，写入章节目录。"""
    monkeypatch.delenv("ML4T_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("ML4T_CHAPTER_OUTPUT_DIR", raising=False)

    # 使用 create=False，避免在真实仓库中创建目录。
    path = get_output_dir(7, "etfs", create=False)
    assert path == get_chapter_dir(7) / "output" / "etfs"


def test_get_output_dir_redirects_under_ml4t_output_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    monkeypatch.delenv("ML4T_CHAPTER_OUTPUT_DIR", raising=False)

    path = get_output_dir(7, "etfs")
    assert path == tmp_path / "ch07_etfs"
    assert path.exists()


def test_get_output_dir_chapter_specific_env_wins_over_global(tmp_path, monkeypatch) -> None:
    """ML4T_CHAPTER_OUTPUT_DIR 的优先级应高于 ML4T_OUTPUT_DIR。"""
    ch_dir = tmp_path / "chapter-only"
    global_dir = tmp_path / "global"
    monkeypatch.setenv("ML4T_CHAPTER_OUTPUT_DIR", str(ch_dir))
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(global_dir))

    path = get_output_dir(11, "etfs")
    assert path.parent == ch_dir
    assert not str(path).startswith(str(global_dir))


def test_get_output_dir_zero_pads_chapter_number(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))
    monkeypatch.delenv("ML4T_CHAPTER_OUTPUT_DIR", raising=False)

    assert get_output_dir(3, "x").name == "ch03_x"
    assert get_output_dir(11, "x").name == "ch11_x"


# -----------------------------------------------------------------------------
# get_case_study_dir — test-mode redirection
# -----------------------------------------------------------------------------


def test_get_case_study_dir_production_path(monkeypatch) -> None:
    """未设置环境变量时，写入 case_studies/{id}/ 目录。"""
    monkeypatch.delenv("ML4T_OUTPUT_DIR", raising=False)

    path = get_case_study_dir("etfs", create=False)
    assert path == REPO_ROOT / "case_studies" / "etfs"


def test_get_case_study_dir_redirects_under_ml4t_output_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    path = get_case_study_dir("etfs")
    assert path == tmp_path / "etfs"
    assert path.exists()


def test_get_case_study_dir_create_false_does_not_mkdir(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    path = get_case_study_dir("etfs", create=False)
    assert not path.exists()


def test_get_case_study_dir_create_true_is_idempotent(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    first = get_case_study_dir("etfs", create=True)
    second = get_case_study_dir("etfs", create=True)
    assert first == second
    assert first.exists()


class TestRequireChapterInputs:
    """章节输入缺失时，笔记本必须停止运行，不能使用默认值代替。

    章节输出均由 gitignore 排除，因此全新克隆或工作树中都没有这些输入。此前 `06_itch_intraday_patterns` 会回退到知名股票代码，正常完成、以 0 退出，并生成一页内容，其中四张图均缩减至空；来源签名和提交钩子也都通过了，因此这张空白页面可以提交。
    """

    def test_present_inputs_pass_silently(self, tmp_path: Path) -> None:
        present = tmp_path / "trades.parquet"
        present.write_bytes(b"")

        require_chapter_inputs({present: "05_itch_trading_activity"})

    def test_a_missing_input_raises_and_names_its_producer(self, tmp_path: Path) -> None:
        missing = tmp_path / "trade_summary.parquet"

        with pytest.raises(FileNotFoundError) as excinfo:
            require_chapter_inputs({missing: "05_itch_trading_activity"})

        message = str(excinfo.value)
        assert "trade_summary.parquet" in message
        assert "05_itch_trading_activity" in message

    def test_every_missing_input_is_reported_not_just_the_first(self, tmp_path: Path) -> None:
        """读者修复一个缺失项并重新运行后，不应还得手动寻找下一个缺失项。"""
        first = tmp_path / "trade_summary.parquet"
        second = tmp_path / "trades.parquet"
        third = tmp_path / "messages"

        with pytest.raises(FileNotFoundError) as excinfo:
            require_chapter_inputs(
                {
                    first: "05_itch_trading_activity",
                    second: "05_itch_trading_activity",
                    third: "01_itch_parser",
                }
            )

        message = str(excinfo.value)
        assert "trade_summary.parquet" in message
        assert "trades.parquet" in message
        assert "01_itch_parser" in message

    def test_a_present_input_is_not_reported_alongside_a_missing_one(self, tmp_path: Path) -> None:
        present = tmp_path / "trades.parquet"
        present.write_bytes(b"")
        missing = tmp_path / "trade_summary.parquet"

        with pytest.raises(FileNotFoundError) as excinfo:
            require_chapter_inputs(
                {present: "05_itch_trading_activity", missing: "05_itch_trading_activity"}
            )

        assert "trades.parquet" not in str(excinfo.value)

    def test_a_directory_input_counts_as_present(self, tmp_path: Path) -> None:
        """01_itch_parser 会生成一个按消息类型划分分区的目录。"""
        messages = tmp_path / "messages"
        messages.mkdir()

        require_chapter_inputs({messages: "01_itch_parser"})


# -----------------------------------------------------------------------------
# registry_readonly_uri
# -----------------------------------------------------------------------------


def _wal_registry(directory: Path) -> Path:
    """像案例研究那样创建一个 WAL 模式、且包含一条已提交记录的注册表。"""
    path = directory / "registry.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE training_runs (config_name TEXT)")
        db.execute("INSERT INTO training_runs VALUES ('ols')")
        db.commit()
    return path


def _unwritable(directory: Path) -> None:
    """像 scripts/download_artifacts.py 安装数据包时一样，移除文件写权限。"""
    for path in [directory, *directory.rglob("*")]:
        path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


class TestRegistryReadonlyUri:
    def test_a_live_registry_is_read_through_the_write_ahead_log(self, tmp_path: Path) -> None:
        """读取方连接后提交的行位于 -wal 文件中，而非主数据库文件。"""
        registry = _wal_registry(tmp_path)
        with closing(sqlite3.connect(registry)) as writer:
            reader = sqlite3.connect(registry_readonly_uri(registry), uri=True)
            with closing(reader):
                writer.execute("INSERT INTO training_runs VALUES ('ridge')")
                writer.commit()

                names = {row[0] for row in reader.execute("SELECT config_name FROM training_runs")}

        assert names == {"ols", "ridge"}

    def test_a_live_registry_connection_cannot_write(self, tmp_path: Path) -> None:
        registry = _wal_registry(tmp_path)

        with (
            closing(sqlite3.connect(registry_readonly_uri(registry), uri=True)) as reader,
            pytest.raises(sqlite3.OperationalError),
        ):
            reader.execute("INSERT INTO training_runs VALUES ('gbm')")

    def test_a_question_mark_in_the_path_is_not_read_as_uri_syntax(self, tmp_path: Path) -> None:
        """未经处理的 f-string 会在 `?` 处截断路径，导致打开其他文件或无法打开任何文件。"""
        awkward = tmp_path / "run?log#1"
        awkward.mkdir()
        registry = _wal_registry(awkward)

        with closing(sqlite3.connect(registry_readonly_uri(registry), uri=True)) as reader:
            names = {row[0] for row in reader.execute("SELECT config_name FROM training_runs")}

        assert names == {"ols"}

    def test_an_installed_bundle_is_readable_from_an_unwritable_tree(self, tmp_path: Path) -> None:
        """WAL 读取方必须创建 -shm 边车文件，除非明确告知数据库文件不可修改。"""
        run_log = tmp_path / "run_log"
        run_log.mkdir()
        registry = _wal_registry(run_log)
        _unwritable(run_log)

        try:
            with closing(sqlite3.connect(registry_readonly_uri(registry), uri=True)) as reader:
                names = {row[0] for row in reader.execute("SELECT config_name FROM training_runs")}
        finally:
            for path in [run_log, *run_log.rglob("*")]:
                path.chmod(path.stat().st_mode | stat.S_IWUSR)

        assert names == {"ols"}
