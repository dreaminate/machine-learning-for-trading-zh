"""审计必须说明遍历的是哪棵目录树，并拒绝遍历错误的目录树。

未提交的旧版本审计曾报告 144 次拟合缺少 `crypto_perps_funding/financial`，但文件实际位于已登记 hash 对应的规范路径下，连续两个月未变。
案例研究的 `features/` 是指向 artifacts 根目录的符号链接；若审计未解析该链接，或运行时链接不存在，就会将 registry 与拟合过程从未读取的目录树进行比较。
这些测试固定了避免该问题的两项行为：显式指定根目录以解析路径，以及不允许将不完整范围误判为干净范围。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "artifact_audit", REPO_ROOT / "scripts" / "artifact_audit.py"
)
assert _spec and _spec.loader
audit_module = importlib.util.module_from_spec(_spec)
sys.modules["artifact_audit"] = audit_module
_spec.loader.exec_module(audit_module)


def write_parquet_like(path: Path, payload: bytes) -> str:
    """审计将对该文件计算 hash。内容不必是 parquet；这里只关心后缀和 hash，使用真实 parquet 测到的会是 polars 而非审计逻辑。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def make_registry(db_path: Path, specs: list[dict]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.execute("CREATE TABLE training_runs (training_hash TEXT, spec_json TEXT)")
    connection.executemany(
        "INSERT INTO training_runs VALUES (?, ?)",
        [(f"h{i:04d}", json.dumps(spec)) for i, spec in enumerate(specs)],
    )
    connection.commit()
    connection.close()


def spec_with(artifacts) -> dict:
    return {"computation": {"feature_artifacts": artifacts}}


class TestRegisteredArtifacts:
    def test_dict_shape(self):
        spec = json.dumps(spec_with({"financial": {"sha256": "abc", "size": 7}}))
        assert audit_module.registered_artifacts(spec) == [("financial", "abc", 7)]

    def test_list_shape_strips_the_sha256_prefix(self):
        spec = json.dumps(spec_with([{"role": "label", "sha256": "sha256:def"}]))
        assert audit_module.registered_artifacts(spec) == [("label", "def", None)]

    def test_a_spec_with_no_artifacts_yields_nothing(self):
        assert audit_module.registered_artifacts(json.dumps({"computation": {}})) == []
        assert audit_module.registered_artifacts(json.dumps({})) == []

    def test_an_entry_without_a_hash_is_skipped(self):
        spec = json.dumps(spec_with({"financial": {"size": 7}}))
        assert audit_module.registered_artifacts(spec) == []


class TestScope:
    """导致误报的缺陷，以及防止该缺陷的守卫。"""

    @pytest.fixture
    def tree(self, tmp_path, monkeypatch):
        artifacts = tmp_path / "artifacts"
        checkout = tmp_path / "checkout"
        (checkout / "cs").mkdir(parents=True)
        (artifacts / "cs" / "features").mkdir(parents=True)
        (artifacts / "cs" / "labels").mkdir(parents=True)
        (checkout / "cs" / "features").symlink_to(artifacts / "cs" / "features")
        (checkout / "cs" / "labels").symlink_to(artifacts / "cs" / "labels")
        monkeypatch.setattr(audit_module, "get_case_study_dir", lambda name: checkout / name)
        monkeypatch.setattr(audit_module, "CASE_STUDIES", ("cs",))
        return artifacts, checkout

    def test_walk_follows_the_symlink_and_finds_the_artifact(self, tree):
        artifacts, _ = tree
        sha = write_parquet_like(artifacts / "cs" / "features" / "financial.parquet", b"x")
        on_disk, scope, _absent = audit_module.walk("cs", (artifacts).resolve())
        assert sha in on_disk
        assert str((artifacts / "cs" / "features").resolve()) in " ".join(scope)

    def test_a_directory_outside_the_declared_root_is_a_hard_error(self, tmp_path, monkeypatch):
        """具体的错误范围：checkout 持有它自己的 features 目录（OWN），而不是符号链接。"""
        elsewhere = tmp_path / "throwaway"
        (elsewhere / "cs" / "features").mkdir(parents=True)
        write_parquet_like(elsewhere / "cs" / "features" / "financial.parquet", b"y")
        monkeypatch.setattr(audit_module, "get_case_study_dir", lambda name: elsewhere / name)
        with pytest.raises(SystemExit) as caught:
            audit_module.walk("cs", (tmp_path / "artifacts").resolve())
        assert "never read" in str(caught.value)

    def test_the_root_defaults_to_where_the_artifacts_live_not_the_checkout(self, tree):
        artifacts, checkout = tree
        write_parquet_like(artifacts / "cs" / "features" / "financial.parquet", b"z")
        root = audit_module.default_artifacts_root(("cs",))
        assert root == artifacts.resolve()
        assert root != (checkout).resolve()

    def test_a_present_artifact_is_not_reported_missing(self, tree, capsys):
        artifacts, checkout = tree
        sha = write_parquet_like(artifacts / "cs" / "features" / "financial.parquet", b"present")
        make_registry(
            checkout / "cs" / "run_log" / "registry.db",
            [spec_with({"financial": {"sha256": sha, "size": 7}})] * 3,
        )
        total, unaudited, unseen = audit_module.audit(("cs",), artifacts.resolve())
        assert (total, unaudited) == (0, [])
        assert "every named artifact present" in capsys.readouterr().out

    def test_an_absent_artifact_is_reported_with_its_fit_count(self, tree, capsys):
        artifacts, checkout = tree
        write_parquet_like(artifacts / "cs" / "features" / "other.parquet", b"other")
        make_registry(
            checkout / "cs" / "run_log" / "registry.db",
            [spec_with({"model_based": {"sha256": "deadbeef" * 8, "size": 11}})] * 31,
        )
        total, unaudited, unseen = audit_module.audit(("cs",), artifacts.resolve())
        assert (total, unaudited) == (31, [])
        assert "named by 31 fits" in capsys.readouterr().out


class TestPartialScopeCannotReadAsClean:
    def test_a_missing_registry_is_named_and_returned(self, tmp_path, monkeypatch, capsys):
        artifacts = tmp_path / "artifacts"
        checkout = tmp_path / "checkout"
        (artifacts / "cs" / "features").mkdir(parents=True)
        (checkout / "cs").mkdir(parents=True)
        (checkout / "cs" / "features").symlink_to(artifacts / "cs" / "features")
        monkeypatch.setattr(audit_module, "get_case_study_dir", lambda name: checkout / name)
        total, unaudited, unseen = audit_module.audit(("cs",), artifacts.resolve())
        assert (total, unaudited, unseen) == (0, ["cs"], [])
        assert "NOT AUDITED" in capsys.readouterr().out

    def test_main_exits_2_when_the_scope_was_partial(self, tmp_path, monkeypatch, capsys):
        """范围不完整时，即使报告缺少 0 项也不得以 0 退出：这正是要修复的缺陷。"""
        artifacts = tmp_path / "artifacts"
        checkout = tmp_path / "checkout"
        (artifacts / "cs" / "features").mkdir(parents=True)
        (checkout / "cs").mkdir(parents=True)
        (checkout / "cs" / "features").symlink_to(artifacts / "cs" / "features")
        monkeypatch.setattr(audit_module, "get_case_study_dir", lambda name: checkout / name)
        monkeypatch.setattr(audit_module, "CASE_STUDIES", ("cs",))
        monkeypatch.setattr(sys, "argv", ["artifact_audit.py"])
        assert audit_module.main() == 2
        assert "PARTIAL" in capsys.readouterr().out


class TestAnAbsentDirectoryIsNotACleanScope:
    """此前一直静默的问题，也是错误结果看起来可信的原因。

    未审计的*case study* 会打印 PARTIAL 并列出自身。已审计范围中缺失的产物*directory* 会在 scope block 中间打印一条 ABSENT，不计算 hash，
    随后将该案例中的每次 fit 都计为缺少产物，最后只打印总数并以 exit 1 退出。2026-09-14 在一个 checkout 中测得：`us_equities_panel` 有 `run_log`，
    但没有 `features/`；审计报告 393 次 fit 缺失，而名为 `financial.parquet` 的文件实际仍在磁盘上，大小恰好为 MISSING 行中引用的 4,478,156,899 字节。
    """

    @pytest.fixture
    def blind_tree(self, tmp_path, monkeypatch):
        artifacts = tmp_path / "artifacts"
        checkout = tmp_path / "checkout"
        (artifacts / "cs" / "labels").mkdir(parents=True)
        (checkout / "cs").mkdir(parents=True)
        # labels/ 是符号链接；features/ 完全不存在，这是 git 忽略的符号链接尚未创建时
        # worktree 中的常见状态。
        (checkout / "cs" / "labels").symlink_to(artifacts / "cs" / "labels")
        make_registry(
            checkout / "cs" / "run_log" / "registry.db",
            [spec_with({"financial": {"sha256": "deadbeef", "size": 4_478_156_899}})] * 393,
        )
        monkeypatch.setattr(audit_module, "get_case_study_dir", lambda name: checkout / name)
        monkeypatch.setattr(audit_module, "CASE_STUDIES", ("cs",))
        return artifacts, checkout

    def test_the_case_study_is_not_counted_at_all(self, blind_tree, capsys):
        artifacts, _ = blind_tree
        total, unaudited, unseen = audit_module.audit(("cs",), artifacts.resolve())
        assert total == 0, "a case study whose tree was not fully seen must contribute nothing"
        assert unaudited == []
        assert len(unseen) == 1 and unseen[0].startswith("cs/features")
        assert "393" not in capsys.readouterr().out

    def test_main_prints_no_total_and_exits_2(self, blind_tree, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["artifact_audit.py"])
        assert audit_module.main() == 2
        out = capsys.readouterr().out
        assert "PARTIAL" in out
        assert "cs/features" in out
        # 关键在于：不能输出任何可能被误认为最终答案的数字。
        assert "fits name an artifact that is not on disk" not in out
