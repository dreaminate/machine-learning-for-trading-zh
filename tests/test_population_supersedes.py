"""笔记本声明的 population hash 何时可以提交给注册表。

发布 population 后又更改 training identity 的建模笔记本，必须指出它要替换的快照，否则
``OfficialPopulation.create`` 会拒绝写入。声明的哈希位于已提交源码中，因此同一声明必须同时适用于作者重新拟合、
作者重新运行，以及使用全新克隆的读者；对方的 ``run_log/`` 被 gitignore 忽略，因此为空。``population_supersedes``
是唯一的决策点；下方每个案例都曾因人工判断该值而导致笔记本出错。
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pytest

from case_studies.research import (
    OfficialPopulation,
    population_supersedes,
    published_population_names_at,
    superseded_members,
    superseded_members_at,
    supersedes_for_run,
)
from case_studies.research import population as population_module
from case_studies.research.contracts import ExecutionTier
from case_studies.research.workspace import Study, open_study
from tests.test_research_workspace import _seed_release

REPO_ROOT = Path(__file__).resolve().parents[1]

MEMBERS_ONE = ("aaaa11112222", "bbbb11112222")
MEMBERS_TWO = ("cccc33334444", "dddd33334444")


@pytest.fixture
def study(tmp_path: Path) -> Study:
    return Study.open(
        "etfs", workspace=tmp_path / "workspace", release_root=_seed_release(tmp_path)
    )


def _publish(study: Study, members, *, supersedes: str | None = None) -> OfficialPopulation:
    return OfficialPopulation.create(
        study,
        name="etfs-linear-validation-v1",
        member_kind="prediction",
        members=list(members),
        supersedes=supersedes,
    )


class TestWhatTheHelperDecides:
    def test_an_empty_declaration_is_never_offered(self, study: Study) -> None:
        assert population_supersedes(study, name="etfs-linear-validation-v1", declared="") is None
        assert population_supersedes(study, name="etfs-linear-validation-v1", declared=None) is None

    def test_a_clean_clone_withholds_the_declared_hash(self, study: Study) -> None:
        # 该名称下尚未发布任何内容，这正是读者看到的情况：`run_log/` 被 gitignore 忽略，因此注册表中没有可供替代的 generation。
        # 此处若提供哈希，`create` 会拒绝一个声称要替代已有内容的首个版本，读者的运行会在写入 population 时、尚未拟合前中止。
        assert (
            population_supersedes(study, name="etfs-linear-validation-v1", declared="feedfacefeed")
            is None
        )

    def test_the_refit_offers_the_hash_of_the_generation_in_force(self, study: Study) -> None:
        # 作者持有 generation one，并声明它以发布 generation two。
        first = _publish(study, MEMBERS_ONE)
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash

    def test_the_re_run_offers_the_hash_the_generation_in_force_superseded(
        self, study: Study
    ) -> None:
        # generation two 已生效，且它自己的 `supersedes` 指向 generation one；笔记本仍声明的也是它。
        # 再次提供该哈希会得到相同快照，因此笔记本会解析到自己发布的 population，而不会写入第三个版本。
        first = _publish(study, MEMBERS_ONE)
        second = _publish(study, MEMBERS_TWO, supersedes=first.hash)
        assert second.hash != first.hash
        assert population_supersedes(study, name=second.name, declared=first.hash) == first.hash

    def test_a_hash_that_names_neither_is_withheld(self, study: Study) -> None:
        # 此时 `create` 会拒绝并指出所需哈希；这比辅助函数猜测声明中没有描述的沿袭关系更合理。
        _publish(study, MEMBERS_ONE)
        assert (
            population_supersedes(study, name="etfs-linear-validation-v1", declared="0123456789ab")
            is None
        )

    def test_a_narrowed_run_under_its_own_name_is_withheld(self, study: Study) -> None:
        # 调用方指定的 POPULATION_NAME 没有此前的 generation，因此不能沿用适用于 canonical 名称的声明。
        first = _publish(study, MEMBERS_ONE)
        assert population_supersedes(study, name="etfs-linear-scratch", declared=first.hash) is None


class TestTheDecisionsItReplaces:
    """下列每一项都对应一种曾经采用的人工决策方式，而且每一种都会在某处出错。"""

    def test_offering_the_hash_whenever_any_generation_exists_is_not_the_rule(
        self, study: Study
    ) -> None:
        # 在全新克隆上的第二次运行：第一次运行写入 generation one，它自己的 `supersedes` 为 None，且其哈希与笔记本声明的不同。
        # “存在一个 generation”这一判断为真，因此那条规则会提供声明的哈希并写入一个无人要求的 generation；辅助函数会扣留该哈希。
        _publish(study, MEMBERS_ONE)
        assert (
            population_supersedes(study, name="etfs-linear-validation-v1", declared="feedfacefeed")
            is None
        )

    def test_matching_only_the_supersedes_column_blocks_the_refit(self, study: Study) -> None:
        # 若只检查 `current.supersedes == declared`，就会扣留作者持有 generation one、并声明它以发布 generation two 时所需的哈希；
        # 这等于为了修复全新克隆读者的问题而阻止正常发布。辅助函数会在此时提供哈希。
        first = _publish(study, MEMBERS_ONE)
        assert first.supersedes is None
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash


class TestWhatALaterGenerationRetires:
    """下游阶段必须使用 `superseded_members`，而不是 catalog。

    `identity_status` 表示写入该行时使用的 schema 版本。它无法区分生成方发布的 generation 与被其替代的 generation，因此按它筛选的
    backtest 会同时纳入两代并成功运行：总体规模超过两倍，且已退役的一半会被冻结到下一次发布的内容中。
    """

    def test_nothing_is_retired_before_anything_is_superseded(self, study: Study) -> None:
        assert superseded_members(study) == frozenset()
        _publish(study, MEMBERS_ONE)
        assert superseded_members(study) == frozenset()

    def test_a_registry_with_no_population_table_retires_nothing(self, tmp_path: Path) -> None:
        """读者的全新克隆，以及 schema 完整的 workspace 无法到达的分支。

        `Study.open(workspace=...)` 会运行 `_open_registry`，并创建一个空的 `official_populations` 表，因此以此方式构建的 study 会通过
        no-generations 返回路径退出，根本不会触及缺表处理逻辑。只有从两个注册表中都删除该表，才能测试该处理逻辑。
        """
        fresh = Study.open(
            "etfs", workspace=tmp_path / "fresh", release_root=_seed_release(tmp_path)
        )
        for root in (fresh.root, fresh.release_case_root):
            db_path = root / "run_log" / "registry.db"
            if not db_path.exists():
                continue
            with sqlite3.connect(db_path) as db:
                db.execute("DROP TABLE IF EXISTS official_populations")
                db.execute("DROP TABLE IF EXISTS official_population_members")
        assert superseded_members(fresh) == frozenset()

    def test_a_workspace_reads_the_released_registry_s_lineage(self, tmp_path: Path) -> None:
        """叠加数据所在的位置；只读取 `study.root` 会在这里出错。

        `PredictionCatalog.table()` 会将 workspace 注册表中没有的已发布记录叠加进来，而它们的沿袭关系保存在已发布注册表中——
        `Study.open` 从不复制该注册表。workspace 有自己的 `official_populations` 表，创建时 schema 完整但为空；因此只读取
        `study.root` 时找不到任何已退役成员，筛选也就不起作用。这与全局形式属于同一种故障，只是触发路径不同。
        """
        release_root = _seed_release(tmp_path)
        published = Study.open("etfs", release_root=release_root, workspace=tmp_path / "author")
        first = _publish(published, MEMBERS_ONE)
        _publish(published, MEMBERS_TWO, supersedes=first.hash)
        # 将作者发布的内容移入 release 根目录，也就是读者会看到的位置。
        released_db = published.release_case_root / "run_log" / "registry.db"
        released_db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(published.root / "run_log" / "registry.db", released_db)

        reader = Study.open("etfs", release_root=release_root, workspace=tmp_path / "reader")
        assert reader.root != reader.release_case_root
        assert superseded_members(reader) == frozenset(MEMBERS_ONE)

    def test_a_refit_retires_the_generation_it_replaced(self, study: Study) -> None:
        first = _publish(study, MEMBERS_ONE)
        _publish(study, MEMBERS_TWO, supersedes=first.hash)
        assert superseded_members(study) == frozenset(MEMBERS_ONE)

    def test_an_identity_the_refit_still_lists_is_not_retired(self, study: Study) -> None:
        # 此案例说明应按成员而非 population 处理：两个身份中有一个在重新拟合后发生变化，就只退役一个成员。若整个前代都退役，
        # 就会删除一个仍由其生成方原样发布的 prediction set。
        kept, moved = MEMBERS_ONE
        first = _publish(study, (kept, moved))
        _publish(study, (kept, "eeee55556666"), supersedes=first.hash)
        assert superseded_members(study) == frozenset({moved})

    def test_the_whole_chain_is_retired_not_only_the_last_step(self, study: Study) -> None:
        first = _publish(study, MEMBERS_ONE)
        second = _publish(study, MEMBERS_TWO, supersedes=first.hash)
        third = ("eeee55556666", "ffff55556666")
        _publish(study, third, supersedes=second.hash)
        assert superseded_members(study) == frozenset(MEMBERS_ONE) | frozenset(MEMBERS_TWO)

    def test_another_name_s_lineage_is_independent(self, study: Study) -> None:
        # population 名称没有统一约定，因此判断必须依据沿袭关系，而非名称。缩减运行自己的链只会退役它自己的前代。
        first = _publish(study, MEMBERS_ONE)
        _publish(study, MEMBERS_TWO, supersedes=first.hash)
        scratch = OfficialPopulation.create(
            study,
            name="etfs-linear-scratch",
            member_kind="prediction",
            members=["9999aaaabbbb"],
        )
        assert scratch.hash not in superseded_members(study)
        assert superseded_members(study) == frozenset(MEMBERS_ONE)

    def test_a_backtest_lineage_does_not_retire_a_prediction(self, study: Study) -> None:
        # 不同 kind 属于不同链：重新回测会替代回测身份，不应被理解为退役其所使用的 prediction set。
        first = OfficialPopulation.create(
            study, name="etfs-baselines", member_kind="backtest", members=["1111bbbb2222"]
        )
        OfficialPopulation.create(
            study,
            name="etfs-baselines",
            member_kind="backtest",
            members=["3333bbbb4444"],
            supersedes=first.hash,
        )
        assert superseded_members(study, member_kind="prediction") == frozenset()
        assert superseded_members(study, member_kind="backtest") == frozenset({"1111bbbb2222"})

    def test_a_stale_snapshot_under_another_name_cannot_un_retire_a_generation(
        self, study: Study
    ) -> None:
        """这个案例说明全局形式在真实数据上为何错误。

        缩减或 preview 运行会冻结当天 catalog 中内容的快照，而且该快照会永久以自己的名称保持生效。此时询问
        “是否有人退役了它，且当前没有任何有效快照列出它”会得到否：旧快照仍列有已退役成员，因此重新拟合看起来就像从未发生。

        2026-08-25 在 `fx_pairs` 测得：重新拟合 `tabular_dl` 退役了 72 个 prediction set；前一天冻结的
        `fx_pairs:preflight-baselines` 仍列出全部 72 个。全局形式返回零个已退役成员，回测 sweep 会像没有筛选器一样同时运行两代。
        当时所有 unit test 都通过。
        """
        first = _publish(study, MEMBERS_ONE)
        OfficialPopulation.create(
            study,
            name="fx-preflight-baselines",
            member_kind="prediction",
            members=list(MEMBERS_ONE),
        )
        _publish(study, MEMBERS_TWO, supersedes=first.hash)
        assert superseded_members(study) == frozenset(MEMBERS_ONE)

    def test_a_registry_error_that_is_not_a_missing_table_propagates(self, tmp_path: Path) -> None:
        """被此处替换的全局捕获会把所有失败都变成“nothing is retired”。

        锁超时、I/O 错误和迁移到一半的 schema，都不能证明没有 generation 被替代；对这些情况返回空集合，是本模块要防止的
        静默错误答案——sweep 会同时运行两代，并报告每个成员都已完成。只有文件缺失或表缺失才表示从未写入任何内容。
        """
        study = Study.open(
            "etfs", workspace=tmp_path / "broken", release_root=_seed_release(tmp_path)
        )
        _publish(study, MEMBERS_ONE)
        with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
            db.execute("ALTER TABLE official_populations RENAME COLUMN supersedes_hash TO gone")
        with pytest.raises(sqlite3.OperationalError, match="supersedes_hash"):
            superseded_members(study)

    def test_a_hash_superseded_in_either_registry_is_superseded(self, tmp_path: Path) -> None:
        """替代关系具有单调性，因此两个根目录中的边取并集即可合并。

        两个根目录状态不一致是常态，不是特殊情况。作者会把 workspace 注册表复制到 release 根目录——这正是
        `test_a_workspace_reads_the_released_registry_s_lineage` 所描述的读者视角——然后重新拟合，导致 release 根目录仍把
        generation A 作为未被替代的链顶，而 workspace 已持有 A -> B。每次 release 之后都会处于这种状态。

        旧根目录不能独立证明 A 仍在发布；它只是同一内容寻址链的旧副本。若按每个根目录判断链顶，并让任一根目录中的链顶继续有效，
        落后的根目录就能否决其所持名称对应的所有退役操作；与此同时，`PredictionCatalog.table()` 继续将 generation A 的行叠加到
        workspace 中，导致 sweep 同时运行两代。这正是此函数要阻止的故障。
        """
        release_root = _seed_release(tmp_path)
        author = Study.open("etfs", release_root=release_root, workspace=tmp_path / "author")
        first = _publish(author, MEMBERS_ONE)
        released_db = author.release_case_root / "run_log" / "registry.db"
        released_db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(author.root / "run_log" / "registry.db", released_db)

        refitter = Study.open("etfs", release_root=release_root, workspace=tmp_path / "refit")
        shutil.copy(released_db, refitter.root / "run_log" / "registry.db")
        _publish(refitter, MEMBERS_TWO, supersedes=first.hash)
        assert superseded_members(refitter) == frozenset(MEMBERS_ONE)


class TestTheModelExecutionEntryPoint:
    """模型执行笔记本会调用 `supersedes_for_run`。

    它补充了上方决策无法获知的一项信息——本次运行计划采用的 tier——其余逻辑都交由其他实现处理；因此笔记本无需自行判断
    `EXECUTION_TIER`，而声明的哈希何时可以提交也只有一处实现。
    """

    def test_a_preview_never_offers_the_hash(self, study: Study) -> None:
        first = _publish(study, MEMBERS_ONE)
        assert (
            supersedes_for_run(
                study,
                population_name=first.name,
                declared=first.hash,
                execution_tier="preview",
            )
            is None
        )

    def test_a_canonical_run_gets_the_shared_decision(self, study: Study) -> None:
        first = _publish(study, MEMBERS_ONE)
        assert (
            supersedes_for_run(
                study,
                population_name=first.name,
                declared=first.hash,
                execution_tier="canonical",
            )
            == first.hash
        )
        # 此处扣留它不持有的哈希，理由与 `population_supersedes` 扣留它的理由相同：`create` 会拒绝该哈希，并指出它要求的哈希。
        assert (
            supersedes_for_run(
                study,
                population_name=first.name,
                declared="feedfacefeed",
                execution_tier="canonical",
            )
            is None
        )


def _symlinked_worktree(tmp_path: Path, published: Study) -> Path:
    """按维护者工作树的实际布局创建夹具，而非仅作文字描述。

    `features`、`labels` 和 `run_log` 都是指向共享制品存储的符号链接，`create_experiment` 无法复制这些目录；因此
    `open_study(execution_tier="preview")` 会走原地读取分支，并返回一个 `root` *就是* canonical 案例目录的 study，
    只有写入会被重定向。preview 正是在这种布局下读取 canonical 记录；若将它指向手工创建的隔离根目录，无论防护是否存在，
    测试都会通过。
    """
    release_root = tmp_path / "worktree"
    case_dir = release_root / "case_studies" / "etfs"
    case_dir.mkdir(parents=True)
    (release_root / "case_studies" / "config").symlink_to(
        REPO_ROOT / "case_studies" / "config", target_is_directory=True
    )
    (case_dir / "config").symlink_to(
        REPO_ROOT / "case_studies" / "etfs" / "config", target_is_directory=True
    )
    for generated in ("features", "labels", "run_log"):
        target = published.root / generated
        target.mkdir(exist_ok=True)
        (case_dir / generated).symlink_to(target, target_is_directory=True)
    return release_root


class TestThePreviewTier:
    """preview 永远不会创建 official population，因此也不会替代已有 population。

    应从持有 tier 的 study 读取它，而不是查看 `ML4T_OUTPUT_DIR`。因此这些测试会打开真实的 preview study；若只 monkeypatch
    环境变量，断言的就是代码已经不再读取的信号。这正是之前两个测试自洽、却没有描述任何实际行为的原因。
    """

    def test_a_preview_is_never_offered_the_hash(self, study: Study, tmp_path: Path) -> None:
        """维护者分支：preview 读取的注册表就是 canonical 注册表。

        此处扣留哈希的原因不可能是查找失败——查找成功了。只有 tier 会导致扣留。
        """
        first = _publish(study, MEMBERS_ONE)
        # canonical 路径可以解析该哈希，因此 preview 返回的是一项决策，而非“没有结果”：注册表、名称和声明都相同。
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash

        preview = open_study(
            "etfs",
            execution_tier="preview",
            workspace=tmp_path / "preview-workspace",
            release_root=_symlinked_worktree(tmp_path, study),
        )
        # 前提条件：若 `open_study` 将来为使用符号链接的 preview 分配独立根目录，此测试就不再描述当前防护的情形，
        # 届时应重新审视，而非直接删除。
        assert (preview.root / "run_log").is_symlink()
        assert population_supersedes(preview, name=first.name, declared=first.hash) is None

    def test_an_isolated_preview_is_refused_too(self, tmp_path: Path) -> None:
        """CI 分支：环境变量检查永远无法覆盖此路径。

        生成目录不是符号链接时——所有 CI 检出和全新克隆都如此——`open_study` 会通过 `Study.open` 返回一个隔离 study，
        并将其激活为 canonical。因此隔离 preview 被*标记为 canonical*，在 CI 实际运行的唯一分支上从未触发拒绝。维护者机器上的
        拒绝断言会通过；它在 CI 上也会通过，只因为 CI 根本没有尝试触发拒绝。
        """
        preview = open_study(
            "etfs",
            execution_tier="preview",
            workspace=tmp_path / "isolated",
            release_root=_seed_release(tmp_path),
        )
        assert not (preview.root / "run_log").is_symlink()
        with pytest.raises(ValueError, match="preview run cannot create an official population"):
            _publish(preview, MEMBERS_ONE)

    def test_a_canonical_study_opened_alongside_a_preview_still_resolves(
        self, study: Study, tmp_path: Path
    ) -> None:
        """一个进程、两个 study：环境变量无法回答的情况。

        `ML4T_OUTPUT_DIR` 是进程级变量，`activate` 从不清除它，因此读取该变量实际回答的是“是否有任何 preview 处于活动状态”，
        并在两个方向上都得出相反结果：不限定范围时，会对所有后来运行的 canonical study 扣留哈希；按输出根目录限定时，后续 canonical
        激活会清除仍在使用的 preview 标记。tier 保存在 study 自身，因此打开顺序不再重要。
        """
        first = _publish(study, MEMBERS_ONE)
        # 这里特意使用带符号链接的 preview，而非隔离 preview。隔离 preview 的注册表为空，因此无论是否检查 tier 都会返回 `None`；
        # 这样的断言会在它本应发现的缺陷存在时仍然成立。此 preview 读取 canonical 注册表，因此查找会成功，只有 tier 能扣留哈希。
        preview = open_study(
            "etfs",
            execution_tier="preview",
            workspace=tmp_path / "preview-workspace",
            release_root=_symlinked_worktree(tmp_path, study),
        )
        assert population_supersedes(preview, name=first.name, declared=first.hash) is None
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash
        # 然后激活 canonical study；正是这个顺序破坏了按范围读取环境变量的做法：它的标记覆盖了 preview 的标记，导致 preview 被视作 canonical。
        study.activate()
        assert population_supersedes(preview, name=first.name, declared=first.hash) is None
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash

    def test_a_study_that_activates_preview_per_run_is_a_preview_while_it_does(
        self, study: Study
    ) -> None:
        """tier 按每次激活确定，而非仅在打开时确定；两种读取方式都必须成立。

        `linear`、`gbm`、`tabular_dl`、`deep_learning`、`latent_factors` 和 `causal` 都会先打开一个 study，再按运行请求的 tier 调用
        `study.activate(tier)`。这些 study 打开时处于 canonical 状态，因此若防护只读取该字段，运行写入 `.preview` 时仍会显示
        canonical，导致 population 写入共享注册表；本防护正是为避免这一失败而存在。
        """
        first = _publish(study, MEMBERS_ONE)
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash

        study.activate("preview")
        assert study.execution_tier is ExecutionTier.CANONICAL
        assert population_supersedes(study, name=first.name, declared=first.hash) is None
        with pytest.raises(ValueError, match="preview run cannot create an official population"):
            _publish(study, MEMBERS_TWO)

        study.activate("canonical")
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash

    def test_the_refusal_to_create_reads_the_same_signal(
        self, study: Study, tmp_path: Path
    ) -> None:
        """两者使用同一套推导逻辑，避免对 tier 的判断不一致。"""
        preview = open_study(
            "etfs",
            execution_tier="preview",
            workspace=tmp_path / "preview-workspace",
            release_root=_symlinked_worktree(tmp_path, study),
        )
        with pytest.raises(ValueError, match="preview run cannot create an official population"):
            _publish(preview, MEMBERS_TWO)


class TestWhenTheRegistryReadItselfFails:
    """“No generation is published here”只对应一种运行错误，不能代表所有错误。

    全新克隆会因缺表引发 ``no such table: official_populations``。锁超时、I/O 错误和迁移到一半的 schema 也会从同一调用抛出，
    但它们不表示未发布 generation。将这四种情况一律回答为 ``None``，会扣留作者实际持有的前代哈希；随后笔记本会重新拟合所有配置，
    最后又因为没有指定哈希而被 ``create`` 拒绝——这正是声明机制要避免的成本。
    """

    def test_a_missing_table_is_still_the_clean_clone(self, study: Study) -> None:
        db_path = study.root / "run_log" / "registry.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(db_path)
        db.execute("CREATE TABLE IF NOT EXISTS unrelated (x INTEGER)")
        db.commit()
        db.close()
        assert (
            population_supersedes(study, name="etfs-linear-validation-v1", declared="aaaa11112222")
            is None
        )

    def test_a_lock_timeout_propagates(self, study: Study, monkeypatch: pytest.MonkeyPatch) -> None:
        first = _publish(study, MEMBERS_ONE)

        def locked(*args: object, **kwargs: object) -> OfficialPopulation:
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(OfficialPopulation, "one", classmethod(locked))
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            population_supersedes(study, name=first.name, declared=first.hash)

    def test_the_read_waits_as_long_as_every_other_reader_of_this_file(
        self, study: Study, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """driver 端 120s、server 端 60s，这是 ``_open_registry`` 设置的一对超时。

        这些读取会直接打开注册表，而不是通过 ``_open_registry``；后者会运行 schema DDL，并创建全新克隆中本应缺失的表。因此必须在此处设置超时，
        否则会回退到 SQLite 的 5 秒；普通的并发写入争用就可能超过此时长。检查的是 ``population_supersedes`` 实际打开的连接，而非孤立测试辅助函数。
        """
        first = _publish(study, MEMBERS_ONE)
        opened: list[float | None] = []
        real_connect = sqlite3.connect

        def record(path, *args, **kwargs):
            opened.append(kwargs.get("timeout"))
            return real_connect(path, *args, **kwargs)

        monkeypatch.setattr(population_module.sqlite3, "connect", record)
        assert population_supersedes(study, name=first.name, declared=first.hash) == first.hash
        assert opened and all(timeout == 120.0 for timeout in opened)


class TestTheRootBasedForm:
    """`superseded_members_at` 面向目录作答，而非面向 study。

    `14_backtest` 使用 `prediction_rows_at(CASE_DIR)` 读取 catalog，因此不会调用 `Study.open`：后者的每个分支最终都会运行 `activate()`，
    并将笔记本其余操作——包括 `run_backtest(register=True)` 的写入——重定向到激活时选中的根目录。若此处通过 study 查询沿袭关系，得到的会是
    与筛选 catalog 不同的注册表；两者之间的联接会失去意义，而非明显报错。
    """

    def test_it_retires_what_the_study_form_retires(self, study: Study) -> None:
        first = _publish(study, MEMBERS_ONE)
        _publish(study, MEMBERS_TWO, supersedes=first.hash)
        assert superseded_members_at(study.root) == superseded_members(study)
        assert superseded_members_at(study.root) == frozenset(MEMBERS_ONE)

    def test_it_is_member_wise_too(self, study: Study) -> None:
        # 与 study 形式遵循同一规则：两个身份中有一个在重新拟合后发生变化，就只退役一个成员，而非整个前代。
        kept, moved = MEMBERS_ONE
        first = _publish(study, (kept, moved))
        _publish(study, (kept, "eeee55556666"), supersedes=first.hash)
        assert superseded_members_at(study.root) == frozenset({moved})

    def test_it_retires_nothing_before_a_refit(self, study: Study) -> None:
        _publish(study, MEMBERS_ONE)
        assert superseded_members_at(study.root) == frozenset()

    def test_a_directory_with_no_registry_retires_nothing(self, tmp_path: Path) -> None:
        assert superseded_members_at(tmp_path / "absent") == frozenset()

    def test_it_reads_the_root_it_is_given_and_not_another(self, study: Study) -> None:
        """以两个根目录之间的差异，说明笔记本依赖的这一性质。

        传入 release 根目录时，不能返回 workspace 的沿袭关系。否则筛选器回答的注册表就不是 `prediction_rows_at` 实际读取的那个；
        这正是该形式面向根目录、而非 study 的全部原因。
        """
        first = _publish(study, MEMBERS_ONE)
        _publish(study, MEMBERS_TWO, supersedes=first.hash)
        assert superseded_members_at(study.root) == frozenset(MEMBERS_ONE)
        assert superseded_members_at(study.release_case_root) == frozenset()


class TestWhetherARegistryDeclaresPopulationsAtAll:
    """区分“此处未使用”和“此处有缺陷”的问题。

    `OfficialPopulation.one` 对两种情况都会返回相同的 "0 current identities"：从未发布过 population 的注册表，以及发布了多个
    population、却无法解析所查询名称的注册表。`13_model_analysis` 必须区分两者，因为前者是夹具的常见状态，而后者意味着某个模型族的
    行会在没有声明约束的情况下进入每项比较。
    """

    def test_a_registry_with_no_populations_names_none(self, study: Study) -> None:
        assert published_population_names_at(study.root) == frozenset()

    def test_it_names_a_generation_that_is_still_in_force(self, study: Study) -> None:
        first = _publish(study, MEMBERS_ONE)
        assert published_population_names_at(study.root) == frozenset({first.name})

    def test_it_names_a_forked_name_that_will_not_resolve(self, study: Study) -> None:
        """笔记本不能将此情况读作“此注册表未声明任何 population”。

        `create` 会拒绝写入这种状态——同一名称下的第二个 generation 必须声明它替代了什么——因此此处直接在存储层构造这种状态；
        真实情况下，它可能来自手动修改的注册表，或按旧 schema 写入的注册表。两个 generation 之间没有关系边时，该名称就没有唯一答案；
        `OfficialPopulation.one` 会以与“注册表从未发布内容”相同的措辞拒绝它。但该注册表显然声明了 population，因此笔记本必须拒绝比较，
        而不是退回 catalog 准入判断。
        """
        first = _publish(study, MEMBERS_ONE)

        with sqlite3.connect(study.root / "run_log" / "registry.db") as db:
            columns = [row[1] for row in db.execute("PRAGMA table_info(official_populations)")]
            row = dict(
                zip(
                    columns,
                    db.execute(
                        "SELECT * FROM official_populations WHERE population_hash = ?",
                        (first.hash,),
                    ).fetchone(),
                    strict=True,
                )
            )
            row["population_hash"] = "f0rked0000000000"
            db.execute(
                f"INSERT INTO official_populations ({', '.join(columns)}) "
                f"VALUES ({', '.join('?' for _ in columns)})",
                [row[column] for column in columns],
            )

        with pytest.raises(ValueError, match="current identities"):
            OfficialPopulation.one(study, name=first.name)

        assert published_population_names_at(study.root) == frozenset({first.name})

    def test_a_directory_with_no_registry_names_none(self, tmp_path: Path) -> None:
        assert published_population_names_at(tmp_path / "absent") == frozenset()

    def test_a_registry_predating_the_mechanism_must_not_be_asked_to_resolve(
        self, tmp_path: Path
    ) -> None:
        """说明 `13_model_analysis` 为何按此答案分支，而不捕获异常。

        在 official population 机制出现之前写入的注册表没有 `official_populations` 表；对这种注册表，`OfficialPopulation.one` 会引发
        `sqlite3.OperationalError`，而不是对“名称可解析但不存在”引发的 `ValueError`。读者全新克隆中的注册表就是这种情况。因此笔记本必须
        决定*不发起查询*；此处固定了它依赖的组合行为：辅助函数返回答案，resolver 抛出异常。

        如果将来 `one` 改为容忍缺失的表，此测试就会失败，届时它所支撑的分支可以简化。因此此处要断言 resolver 的行为，而不只检查辅助函数。
        """
        case_dir = tmp_path / "etfs"
        (case_dir / "run_log").mkdir(parents=True)
        with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
            db.execute("CREATE TABLE unrelated (x INTEGER)")

        assert published_population_names_at(case_dir) == frozenset()

        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            OfficialPopulation.one(
                Study.at(case_dir, case_study="etfs"), name="etfs-linear-validation-v1"
            )
