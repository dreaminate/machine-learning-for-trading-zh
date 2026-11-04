"""第 14–18 阶段使用的候选池，以及构建该候选池所需的两个步骤。

扫描不会指定要排名的模型族，因此无法询问 `declared_population_members` 中声明的名称是否解析成功；它必须先查询当前有哪些成员生效。仅解析每个已发布名称还不够：缩减运行或预览运行会冻结当天目录中的快照，并永久以该名称保持有效。因此，按名称取并集会通过未更新的冻结名称重新纳入已退役代次。再减去已退役项才能将其移除，本组测试固定验证这两个步骤都存在。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from case_studies.research import OfficialPopulation, Study
from case_studies.utils.notebook_contracts import prediction_members_in_force
from tests.test_research_workspace import _seed_release


@pytest.fixture
def study(tmp_path: Path) -> Study:
    return Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )


def _publish(study: Study, name: str, members, supersedes: str | None = None):
    return OfficialPopulation.create(
        study,
        name=name,
        member_kind="prediction",
        members=sorted(members),
        supersedes=supersedes,
    )


class TestARegistryThatPublishesNothing:
    def test_answers_none_rather_than_an_empty_pool(self, study: Study) -> None:
        """这是调用方据以操作的区别：没有可用于筛选的总体，因此不要执行筛选。若此处返回空集合，就会被解读为“没有预测集符合条件”，从而清空夹具中的每次扫描，也会清空读者全新克隆中的扫描结果。"""
        members, notes = prediction_members_in_force(study)
        assert members is None
        assert notes and "publishes no official populations" in notes[0]


class TestARegistryThatPublishes:
    def test_unions_what_every_name_publishes(self, study: Study) -> None:
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        _publish(study, "etfs-gbm-validation-v1", ["cccc3333"])
        members, notes = prediction_members_in_force(study)
        assert members == frozenset({"aaaa1111", "bbbb2222", "cccc3333"})
        # 夹具没有登记覆盖记录；现在会报告此情况，而不再静默略过：缺少记录表示完整性尚无证据，并不意味着运行中途停止。因此，成员仍留在候选池中，同时会指出这一缺口。
        assert len(notes) == 1
        assert "carry no prediction_coverage row" in notes[0]

    def test_a_superseded_generation_is_not_in_the_pool(self, study: Study) -> None:
        first = _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        _publish(
            study, "etfs-linear-validation-v1", ["aaaa1111", "cccc3333"], supersedes=first.hash
        )
        members, _ = prediction_members_in_force(study)
        assert members == frozenset({"aaaa1111", "cccc3333"})

    def test_a_frozen_name_cannot_reinstate_a_member_its_own_name_retired(
        self, study: Study
    ) -> None:
        """说明为什么需要第二步减法。预览名称当前仍有效——没有任何记录将其替代——因此按名称并集会通过该名称重新返回已退役成员，只有在另一名称下登记的逐名称退役记录才能再次将其移除。"""
        first = _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        _publish(
            study, "etfs-linear-validation-v1", ["aaaa1111", "cccc3333"], supersedes=first.hash
        )
        _publish(study, "etfs-linear-preview", ["aaaa1111", "bbbb2222"])
        members, _ = prediction_members_in_force(study)
        assert "bbbb2222" not in members
        assert members == frozenset({"aaaa1111", "cccc3333"})


class TestAPoolWithAnUnfinishedMember:
    """候选池是排名的来源，因此某成员若评分折数少于要求值，就不能参与排名：窗口越短越容易，其误差会推高排名，而非压低排名。"""

    def _register(self, study: Study, member: str, *, expected: int, scored: int) -> None:
        run_log = study.root / "run_log"
        with sqlite3.connect(run_log / "registry.db") as db:
            # 使用列名，而非位置参数；也不创建 prediction_coverage 表。种子研究已创建了生产函数会写入的 15 列表格，因此
            # `CREATE TABLE IF NOT EXISTS` 并不会创建所声明的三列结构，因为该结构并不存在；其后的按位置插入也会与真实表格冲突。本测试只设置涉及的三列，其余列沿用默认值。
            db.execute(
                "INSERT OR REPLACE INTO prediction_coverage ("
                "  prediction_hash, expected_key_digest, actual_key_digest, n_expected,"
                "  n_actual, n_duplicates, n_missing, n_extra, n_null, n_non_finite,"
                "  n_folds_expected, n_folds_actual, schema_json, artifact_digest, status"
                ") VALUES (?, '', '', 0, 0, 0, 0, 0, 0, 0, ?, ?, '{}', '', 'complete')",
                (member, expected, scored),
            )
            db.executemany(
                "INSERT INTO fold_metrics (prediction_hash, fold_id, computed_at, ic) "
                "VALUES (?, ?, '2026-01-01T00:00:00Z', 0.01)",
                [(member, fold) for fold in range(scored)],
            )
        artifact = run_log / "predictions" / member
        artifact.mkdir(parents=True, exist_ok=True)
        (artifact / "predictions.parquet").write_bytes(b"PAR1")

    def test_refuses_and_names_what_is_short(self, study: Study) -> None:
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        self._register(study, "aaaa1111", expected=5, scored=5)
        self._register(study, "bbbb2222", expected=5, scored=2)
        with pytest.raises(RuntimeError, match="2 of 5 folds scored"):
            prediction_members_in_force(study)

    def test_allows_a_pool_whose_members_all_finished(self, study: Study) -> None:
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        self._register(study, "aaaa1111", expected=5, scored=5)
        self._register(study, "bbbb2222", expected=5, scored=5)
        members, notes = prediction_members_in_force(study)
        assert members == frozenset({"aaaa1111", "bbbb2222"})
        assert notes == []


class TestAMemberThatScoredEveryFoldOnFewerDates:
    """折覆盖完整性无法发现检查点在各折内都已退化的情况。

    若序列模型对某日的每只基金都预测几乎相同的数值，该日就没有可用于排名的分散度，因此会从日频 IC 中剔除。该成员仍会报告所有折均已评分，所以能通过上方的折检查，并受到其未能评分日期的影响而虚高。候选池没有将实际评分日期与解析出的样本资格声明相比较，因此只有发布该成员的笔记本掌握这一信息；从笔记本发布结果中将其剔除，是让该成员退出扫描的唯一方式。
    """

    def test_the_fold_check_passes_it_and_it_stays_in_the_pool(self, study: Study) -> None:
        _publish(study, "etfs-nlinear-validation-v1", ["aaaa1111", "bbbb2222"])
        register = TestAPoolWithAnUnfinishedMember()._register
        register(study, "aaaa1111", expected=5, scored=5)
        register(study, "bbbb2222", expected=5, scored=5)
        members, notes = prediction_members_in_force(study)
        assert members == frozenset({"aaaa1111", "bbbb2222"})
        assert notes == []

    def test_narrowing_the_population_removes_it_from_the_candidate_set(self, study: Study) -> None:
        declared = _publish(study, "etfs-nlinear-validation-v1", ["aaaa1111", "bbbb2222"])
        register = TestAPoolWithAnUnfinishedMember()._register
        register(study, "aaaa1111", expected=5, scored=5)
        register(study, "bbbb2222", expected=5, scored=5)
        # 覆盖率可计算后，`10a_dl_nlinear` 的处理方式：在同一名称下重新发布完整覆盖子集，并注明其替代的已声明代次。
        _publish(study, "etfs-nlinear-validation-v1", ["aaaa1111"], supersedes=declared.hash)
        members, _ = prediction_members_in_force(study)
        assert members == frozenset({"aaaa1111"})


class TestScopingToWhatTheCallerCanAct:
    """``candidates`` 会缩小检查范围，但不会减少检查项。

    若不传入该参数，就会读取每个标签下的所有已发布成员。在 ``nasdaq100_microstructure/14_backtest`` 中，这意味着 784 个成员、94.3 GB 的 ``predictions.parquet``，首个回测前需耗时 8,608 秒；而该运行最终只扫描了 162 个成员，因为另外 537 个属于它永远不会扫描的标签。调用方已知各成员所属标签：它会先构建并缩小 ``pred_index``，然后才发起查询。

    此处也需要断言拒绝情况，以验证检查范围缩小后仍会正确拒绝，而不是跳过检查。
    """

    _register = TestAPoolWithAnUnfinishedMember._register

    def test_the_pool_is_the_intersection(self, study: Study) -> None:
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        _publish(study, "etfs-gbm-validation-v1", ["cccc3333"])
        members, _ = prediction_members_in_force(study, candidates=["aaaa1111", "cccc3333"])
        assert members == frozenset({"aaaa1111", "cccc3333"})

    def test_a_candidate_no_population_publishes_is_not_admitted(self, study: Study) -> None:
        """缩小范围不能增加成员。调用方列表只会缩小候选池，不会扩大候选池。"""
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111"])
        members, _ = prediction_members_in_force(study, candidates=["aaaa1111", "dddd4444"])
        assert members == frozenset({"aaaa1111"})

    def test_omitting_it_is_exactly_todays_answer(self, study: Study) -> None:
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        _publish(study, "etfs-gbm-validation-v1", ["cccc3333"])
        wide, wide_notes = prediction_members_in_force(study)
        same, same_notes = prediction_members_in_force(
            study, candidates=["aaaa1111", "bbbb2222", "cccc3333"]
        )
        assert wide == same
        assert wide_notes == same_notes

    def test_an_unfinished_member_inside_the_scope_still_refuses(self, study: Study) -> None:
        """与之前一样，调用方可以选择的每个成员都必须经过检查。"""
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111", "bbbb2222"])
        self._register(study, "aaaa1111", expected=5, scored=5)
        self._register(study, "bbbb2222", expected=5, scored=2)
        with pytest.raises(RuntimeError, match="2 of 5 folds scored"):
            prediction_members_in_force(study, candidates=["aaaa1111", "bbbb2222"])

    def test_an_unfinished_member_outside_the_scope_does_not(self, study: Study) -> None:
        """用测试明确记录行为变化，避免读者自行发现。

        目前，任意标签下未完成的成员都会拒绝所有运行。该拒绝旨在保护选择结果，而不可被选中的成员也不会破坏选择。因此按标签缩小范围后，只会拒绝实际读取该标签的扫描。失去的只是有关注册表的附带预警，而非对当前运行的保障。
        """
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111"])
        _publish(study, "etfs-gbm-validation-v1", ["bbbb2222"])
        self._register(study, "aaaa1111", expected=5, scored=5)
        self._register(study, "bbbb2222", expected=5, scored=2)

        with pytest.raises(RuntimeError, match="2 of 5 folds scored"):
            prediction_members_in_force(study)

        members, _ = prediction_members_in_force(study, candidates=["aaaa1111"])
        assert members == frozenset({"aaaa1111"})

    def test_a_member_outside_the_scope_is_not_recorded_as_inadmissible(self, study: Study) -> None:
        """固定验证与 `record_prediction_admissibility` 的交互行为，而非依靠推断。

        #1076 会将此测量写入 `prediction_admissibility`，使承载配置解析器直接读取检查结果，而不必提出一个较弱的问题；其约定是：未记录不等于判定不合格。只有经过测量的成员才会写入该表，解析器也只会移除被记录为 NOT admitted 的成员。缩小范围后，更多成员不会被记录，因此本测试固定验证确保安全的这一部分：范围外成员必须在表中缺席，而非写入 `admitted=0`。若将其记录为不合格，一个标签的扫描就可能错误地取消另一个标签承载配置的资格。
        """
        _publish(study, "etfs-linear-validation-v1", ["aaaa1111"])
        _publish(study, "etfs-gbm-validation-v1", ["bbbb2222"])
        self._register(study, "aaaa1111", expected=5, scored=5)
        self._register(study, "bbbb2222", expected=5, scored=5)

        prediction_members_in_force(study, candidates=["aaaa1111"])

        with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
            rows = dict(
                db.execute("SELECT prediction_hash, admitted FROM prediction_admissibility")
            )
        assert rows.get("aaaa1111") == 1, "the member in scope should be recorded as admitted"
        assert "bbbb2222" not in rows, (
            "a member this sweep never measured must be absent, not recorded inadmissible"
        )
