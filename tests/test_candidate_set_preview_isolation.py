"""预览运行不得向 canonical registry 写入候选集。

`OfficialPopulation.create` 会拒绝激活 preview study。`CandidateSet.create` 执行了相同的激活操作，却没有拒绝预览，
因此预览运行能够写入 canonical candidate set，且不会触发任何异常。

`create` 所携带的 tier 检查会拒绝 preview *members*，但这是另一个问题。无论当前激活哪个 tier，`Study` 的 `root` 都是
canonical case 目录，因此 preview 解析出了 *canonical* members：每个成员的 `execution_tier` 都是 `canonical`，成员检查通过，
写入也进入共享 registry。下游没有任何机制能区分该行是由 canonical 运行写入，还是由 preview 写入。

在安全场景中，这个问题才显现出来。对
`crypto_perps_funding/19_strategy_analysis` 进行 preview 时，出现了以下错误：

    ValueError: a changed candidate set named 'crypto-final-selection'
                must explicitly supersedes a840029e01ed

而 `a840029e01ed` 不在 preview workspace 中，而在 canonical crypto registry 中。只有因为该名称已被占用才触发了异常。
2026-09-06 早上，六个案例研究中有五个的名称尚未绑定；在这种情况下，同一调用会直接写入且不作任何提示。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from case_studies.research.comparison import CandidateSet
from case_studies.research.contracts import ExecutionTier
from case_studies.research.workspace import Study


def _study(tmp_path: Path, tier: ExecutionTier) -> Study:
    case_dir = tmp_path / "cs"
    (case_dir / "run_log").mkdir(parents=True, exist_ok=True)
    (case_dir / "config").mkdir(parents=True, exist_ok=True)
    return Study(
        case_study="cs",
        root=case_dir,
        release_root=tmp_path,
        output_root=tmp_path,
        read_only=False,
        entry_point="test",
        manifest={},
        execution_tier=tier,
    )


def test_a_preview_run_cannot_create_a_candidate_set(tmp_path: Path) -> None:
    """必须先触发拒绝，然后才能解析任何内容。

    此处故意不给 `create` 传入 members：它必须因为当前是 preview 而拒绝，而非因为参数为空；因此检查必须放在成员校验之前，
    而不能像原先那样位于其后。若 preview 到达该成员校验，就说明它已经解析了 canonical 结果。
    """
    study = _study(tmp_path, ExecutionTier.PREVIEW)

    with pytest.raises(ValueError, match="preview run cannot create"):
        CandidateSet.create(study, "the-set", [])


def test_an_empty_member_list_is_still_refused_for_a_canonical_run(tmp_path: Path) -> None:
    """这是检查顺序的另一面，确保 preview 检查没有吞掉真实的校验错误。"""
    study = _study(tmp_path, ExecutionTier.CANONICAL)

    with pytest.raises(ValueError, match="at least one member"):
        CandidateSet.create(study, "the-set", [])


def test_a_canonical_run_resolves_to_exactly_the_path_it_resolved_before(
    tmp_path: Path,
) -> None:
    """`CandidateSet` 的调用方比覆盖率门禁多得多。

    只有当 canonical tier 仍将路径指向案例目录本身时，按 tier 的存储根目录路由读写才是安全的；所有现有调用方都依赖这一属性。
    """
    from case_studies.research.comparison import _candidate_set_root

    study = _study(tmp_path, ExecutionTier.CANONICAL)

    assert _candidate_set_root(study) == study.root


def test_a_preview_reads_its_own_workspace_rather_than_the_canonical_registry(
    tmp_path: Path,
) -> None:
    """可见症状：preview 从共享 registry 中解析到了一个 hash。

    canonical registry 中存在此名称对应的 set，而 preview workspace 中没有；因此，指向 canonical 根目录的查询会找到它，
    指向 preview 根目录的查询则找不到。对于尚未绑定的名称，`one` 抛出异常才是正确的 preview 结果：preview 尚未发布任何内容。

    root helper 在测试内部导入，而不是在模块级导入；这样，如果构建中缺少该 helper，失败的是上面的拒绝行为测试，
    而不是整个文件在收集阶段就失败。
    """
    from case_studies.research.comparison import _candidate_set_root

    canonical = _study(tmp_path, ExecutionTier.CANONICAL)
    with sqlite3.connect(canonical.root / "run_log" / "registry.db") as db:
        db.execute(
            "CREATE TABLE candidate_sets (set_hash TEXT PRIMARY KEY, name TEXT, "
            "member_kind TEXT, comparison_contract_json TEXT, created_at TEXT, "
            "git_commit TEXT, supersedes_hash TEXT)"
        )
        db.execute(
            "CREATE TABLE candidate_set_members (set_hash TEXT, member_hash TEXT, ordinal INTEGER)"
        )
        db.execute(
            "INSERT INTO candidate_sets VALUES "
            "('a840029e01ed', 'crypto-final-selection', 'backtest', '{}', '2026-09-06', 'abc', NULL)"
        )
        db.execute("INSERT INTO candidate_set_members VALUES ('a840029e01ed', 'bt', 0)")

    assert CandidateSet.one(canonical, name="crypto-final-selection").hash == "a840029e01ed"

    preview = _study(tmp_path, ExecutionTier.PREVIEW)
    preview_root = _candidate_set_root(preview)
    assert preview_root != preview.root
    (preview_root / "run_log").mkdir(parents=True, exist_ok=True)
    with pytest.raises((ValueError, KeyError, sqlite3.OperationalError)):
        CandidateSet.one(preview, name="crypto-final-selection")
