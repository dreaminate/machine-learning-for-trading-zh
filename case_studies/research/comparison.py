from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from case_studies.utils.registry.specs import canonical_json, compute_hash
from case_studies.utils.registry.store import _git_hash, _open_registry, _utc_now

from .population import SUPERSEDES_LIVE, _refuse_preview_activation
from .results import Result

if TYPE_CHECKING:
    from .workspace import Study


def binding_table(db: sqlite3.Connection) -> str:
    """返回此注册表中记录候选集名称绑定的表。

    若注册表在名称绑定从身份行迁移出去后曾以写入方式打开，则使用 ``candidate_set_names``；否则使用
    ``candidate_sets``——读者克隆的每个注册表以及旧版本写入的每个注册表都属于后一种情况。回退逻辑为每个身份解析一个名称，
    这是这类注册表曾保存的唯一绑定方式。
    """
    exists = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'candidate_set_names'"
    ).fetchone()
    return "candidate_set_names" if exists is not None else "candidate_sets"


def name_bindings(db: sqlite3.Connection, name: str) -> list[tuple[str, str | None]]:
    """返回在 ``name`` 下记录的所有 ``(set_hash, supersedes_hash)``。

    名称是指向候选集的绑定，不属于候选集身份。``candidate_set_names`` 为每个 ``(name, set_hash)`` 保存一行，
    因此一个集合可以有多个名称——例如某个并集最终与其一个输入相同，就需要这种表示；一个名称也可以指向最初以其他名称写入的集合。

    在该表出现之前写入的注册表会将绑定保存在 ``candidate_sets.name`` 中，每个身份对应一个名称。
    此处读取旧字段，才能让 :meth:`CandidateSet.one` 在从未被写入方再次打开的注册表中完成解析；
    读者克隆的每个注册表都属于这种情况。
    """
    table = binding_table(db)
    return db.execute(
        f"SELECT set_hash, supersedes_hash FROM {table} WHERE name = ?",  # noqa: S608 - 固定集合
        (name,),
    ).fetchall()


def _live_heads(bindings: list[tuple[str, str | None]]) -> list[tuple[str, str | None]]:
    """返回某个名称下未被后续代次取代的代次。"""
    replaced = {supersedes for _, supersedes in bindings if supersedes is not None}
    return [binding for binding in bindings if binding[0] not in replaced]


def _unsuperseded_hash(db: sqlite3.Connection, name: str) -> str | None:
    """若唯一，则返回 ``name`` 下未被后续代次取代的那个代次。"""
    heads = _live_heads(name_bindings(db, name))
    return heads[0][0] if len(heads) == 1 else None


def _comparable_protocol_value(field: str, value):
    """将一个协议字段转换为统一形式，以便比较两个生成方对它的声明。

    只有 `feature_artifacts` 需要此处理；原因见 :func:`case_studies.research.results.normalized_feature_artifacts`：
    六个生成方写入映射，而 latent 适配器写入列表，因此基于相同文件拟合的两个成员会声明彼此不兼容。其余字段仍与之前一样逐项精确比较。
    """
    if field != "feature_artifacts":
        return value
    from .results import normalized_feature_artifacts

    return normalized_feature_artifacts(value)


def candidate_set_supersedes(study: Study, *, name: str, declared: str | None) -> str | None:
    """判断是否可以将已声明的候选集代次传给 :meth:`CandidateSet.create`。

    此处对候选集作出的判断，与 :func:`case_studies.research.population.population_supersedes` 对官方总体作出的判断相同。
    之所以需要此逻辑，是因为同一份已提交声明必须适用于 Notebook 无法区分的三种情形：

    - **干净克隆。** ``run_log/`` 被 Git 忽略，因此读者从空注册表开始；该注册表通常甚至没有 ``candidate_sets`` 表，
      因而会抛出 ``OperationalError`` 而非 ``ValueError``。``create`` 会拒绝声称取代了某个对象的首个代次，因此必须不提供
      声明哈希，让读者的运行发布第一个代次。**对作者以外的任何人来说，这是常见情形**；无条件提供哈希会使已发布 Notebook
      无法供其预期读者运行。
    - **重新运行。** 当前代次正是此声明生成的代次，因此 ``current.supersedes == declared``；传入该哈希会解析到已发布的集合，
      而不是新写入一个集合。
    - **重新拟合。** 声明指向当前链的末端；传入后会在该末端之上发布下一代。

    在这三种情形下，声明 :data:`case_studies.research.population.SUPERSEDES_LIVE` 都会解析到链末端，因此这种形式不会过时。
    对候选集而言，这一点比对总体更重要：候选集哈希根据成员及其契约计算，而不是根据它取代的内容计算；
    因此，未改变的重新运行会通过现有名称绑定得到结果，根本不会读取声明。只有成员变化的运行才会读取它，
    而该运行仅接受链末端。

    其他任何值都会被暂不提供；随后 ``create`` 会拒绝操作并指出所需哈希，这比本函数自行猜测更妥当。

    ``CandidateSet.create`` 已接收并强制检查 ``supersedes``；此前缺少共享实现的是这里的判定逻辑。因此，每个声明沿袭关系的
    Notebook 都需要自行解析；而仅 ``crypto_perps_funding`` 就有四个 Notebook 未解析该值，会在读者首次运行时停止。
    """
    if not declared:
        return None
    try:
        current = CandidateSet.one(study, name=name)
    except (ValueError, KeyError, sqlite3.OperationalError):
        # 该名称尚无代次，或根本没有该表：若名称没有解析到唯一的末代，`one` 会抛出 `ValueError`；若表中不含指定哈希，
        # `open` 会抛出 `KeyError`；而干净克隆则没有 `candidate_sets` 表供二者读取。
        return None
    if declared == SUPERSEDES_LIVE:
        # 与 `population_supersedes` 走相同分支，原因相同，对以上两种情形的解释也相同：干净克隆和未绑定名称都已返回
        # None，因此此处存在可扩展的代次。参见 `SUPERSEDES_LIVE`。
        return current.hash
    if declared in (current.supersedes, current.hash):
        return declared
    return None


def _candidate_set_root(study: Study) -> Path:
    """根据当前运行层级，返回读取和写入候选集所用的注册表路径。

    无论当前激活哪个层级，``Study`` 的 ``root`` 都是 canonical 案例目录，因此此前这里的所有读写在 preview 下也会访问
    共享注册表。preview 随后解析的是 *canonical* 成员——因此每个成员的 ``execution_tier`` 都是 ``canonical``，
    :meth:`CandidateSet.create` 中的成员检查也会通过——之后 ``create`` 打开 canonical 注册表并向其中写入。
    下游无法将该行与 canonical 运行写入的行区分开来。

    这不是假设情形。对 ``crypto_perps_funding/19_strategy_analysis`` 执行 preview 时，报错为
    ``a changed candidate set named 'crypto-final-selection' must explicitly supersedes a840029e01ed``；
    ``a840029e01ed`` 不在 preview 工作区中，而是在 canonical 加密注册表中，由该案例研究的 canonical 链写入。
    之所以触发错误，只是因为该名称已经绑定。若名称尚未绑定——例如刚重置的注册表，2026-09-06 早晨六个案例研究中有五个
    处于这种状态——同一调用就会继续写入。暴露此问题的失败情形，恰好是安全的情形。

    :meth:`Study.storage_root` 在 canonical 层级下会返回 canonical 案例目录，因此 canonical 运行解析到的路径与此前完全相同。
    """
    return study.storage_root(study.execution_tier)


@dataclass(frozen=True)
class CandidateSet:
    study: Study
    hash: str
    name: str
    member_kind: str
    members: tuple[str, ...]
    comparison_contract: dict[str, Any]
    supersedes: str | None = None

    @classmethod
    def create(
        cls,
        study: Study,
        name: str,
        members: Iterable[Result],
        *,
        comparison_contract: dict[str, Any] | None = None,
        supersedes: str | None = None,
    ) -> CandidateSet:
        study.require_writable()
        # `OfficialPopulation.create` 会在此处拒绝 preview，而此函数此前不会，尽管二者都会激活到 canonical 注册表。
        # 下方的层级检查拒绝的是 preview 成员，这是另一个问题，因此会通过：preview 下解析出的成员属于 canonical，
        # 所以每个成员读取到的层级都是 `canonical`。`_refuse_preview_activation` 的名称指向的是激活操作，
        # 此处执行的正是该操作。
        _refuse_preview_activation(study)
        study.activate()
        resolved = tuple(members)
        if not resolved:
            raise ValueError("candidate set requires at least one member")
        if any(member.study != study for member in resolved):
            raise ValueError("candidate set member belongs to another study")
        kinds = {member.kind for member in resolved}
        if len(kinds) != 1 or kinds.pop() not in {"prediction", "backtest"}:
            raise ValueError("candidate set members must share prediction or backtest kind")
        member_kind = resolved[0].kind
        if any(member.execution_tier == "preview" for member in resolved):
            raise ValueError("preview results cannot enter a canonical candidate set")
        partial = [
            (member.hash, reason)
            for member in resolved
            if (reason := member.completeness()) is not None
        ]
        if partial:
            detail = "; ".join(f"{member_hash}: {reason}" for member_hash, reason in partial)
            raise ValueError(f"partial results cannot enter a candidate set - {detail}")
        if member_kind == "backtest" and any(
            (member.spec().get("decision_artifact") or {}).get("canonical") is False
            for member in resolved
        ):
            raise ValueError("exploratory decision backtests cannot enter a candidate set")
        ordered = tuple(sorted(resolved, key=lambda member: member.hash))
        protocols = [member.protocol() for member in ordered]
        if any(protocol["split"] != "validation" for protocol in protocols):
            raise ValueError("canonical candidate sets require validation results")

        contract = dict(comparison_contract or {})
        comparable_fields = set(contract.get("comparable_fields") or [])
        base = protocols[0]
        for protocol in protocols[1:]:
            differences = {
                key
                for key in base
                if _comparable_protocol_value(key, base.get(key))
                != _comparable_protocol_value(key, protocol.get(key))
            }
            undeclared = differences - comparable_fields
            if undeclared:
                raise ValueError(
                    f"candidate set contains protocol-incompatible results: {sorted(undeclared)}"
                )
        # 比较时使用规范化形式，存储时仍使用原始形式。`common_protocol` 会参与 `set_hash`；若在此处改写呈现形式，
        # 五个持有候选集的案例研究中共 37 个候选集都将重新计算身份，却不会改变任何答案。真正提出该问题并且此前回答错误的，
        # 是上方的比较逻辑。
        common_protocol = {
            key: value for key, value in base.items() if key not in comparable_fields
        }
        supplied_protocol = contract.get("protocol")
        if supplied_protocol is not None and supplied_protocol != common_protocol:
            raise ValueError("comparison contract protocol does not match its members")
        contract["protocol"] = common_protocol
        contract["comparable_fields"] = sorted(comparable_fields)
        member_hashes = tuple(member.hash for member in ordered)
        if len(set(member_hashes)) != len(member_hashes):
            raise ValueError("candidate set members must be unique")
        set_hash = compute_hash(
            canonical_json(
                {
                    "member_kind": member_kind,
                    "members": member_hashes,
                    "comparison_contract": contract,
                }
            )
        )
        db = _open_registry(_candidate_set_root(study))
        try:
            existing = db.execute(
                "SELECT member_kind, comparison_contract_json FROM candidate_sets WHERE set_hash = ?",
                (set_hash,),
            ).fetchone()
            expected = (member_kind, canonical_json(contract))
            if existing is not None and existing != expected:
                raise ValueError(f"immutable candidate-set conflict for {set_hash}")

            # 身份和名称的写入条件不同，因此必须分别判断。已存储的集合不会重复写入；但尚未绑定到它的名称仍需要写入。
            # 若只根据身份作出两个决定，使用第二个名称请求的集合就会返回已存储的对象，却不会写入名称绑定；
            # 调用方拿到的对象名称因此不存在于注册表中，下一次 `one(name=...)` 就会报错，且没有任何迹象指出原因。
            bound = db.execute(
                "SELECT supersedes_hash FROM candidate_set_names WHERE name = ? AND set_hash = ?",
                (name, set_hash),
            ).fetchone()
            if bound is None:
                # 候选集是派生结果，因此只要注册表或准入规则发生变化，重新运行冻结阶段就会以相同名称生成第二个集合。
                # 两个同时有效的代次会使名称无法解析，并让所有读取方报错；因此集合改变时必须指出要取代哪一代。
                # 原因相同，OfficialPopulation.create 也遵守这一契约。
                head = _unsuperseded_hash(db, name)
                if head is not None and supersedes != head:
                    raise ValueError(
                        f"a changed candidate set named {name!r} must explicitly supersedes {head}"
                    )
                if head is None and supersedes is not None:
                    raise ValueError("first candidate set version cannot supersede another set")
            else:
                supersedes = bound[0]

            if existing is None:
                # `candidate_sets.name` 和 `.supersedes_hash` 记录此身份最初写入时使用的绑定。名称解析读取的是 `candidate_set_names`；
                # 对于早于该表的注册表和读取方，仍保留这两列。
                db.execute(
                    "INSERT INTO candidate_sets "
                    "(set_hash, name, member_kind, comparison_contract_json, created_at, "
                    "git_commit, supersedes_hash) VALUES (?,?,?,?,?,?,?)",
                    (
                        set_hash,
                        name,
                        member_kind,
                        expected[1],
                        _utc_now(),
                        _git_hash(),
                        supersedes,
                    ),
                )
                db.executemany(
                    "INSERT INTO candidate_set_members (set_hash, member_hash, ordinal) "
                    "VALUES (?,?,?)",
                    [(set_hash, value, ordinal) for ordinal, value in enumerate(member_hashes)],
                )
            if bound is None:
                db.execute(
                    "INSERT INTO candidate_set_names "
                    "(name, set_hash, supersedes_hash, created_at, git_commit) VALUES (?,?,?,?,?)",
                    (name, set_hash, supersedes, _utc_now(), _git_hash()),
                )
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
        return cls(study, set_hash, name, member_kind, member_hashes, contract, supersedes)

    @classmethod
    def one(cls, study: Study, *, name: str) -> CandidateSet:
        """解析指定名称下未被其他代次取代的那一代。

        通过哈希仍可读取较早代次，这正是记录沿袭的意义：根据已被取代的集合登记的结果，仍可追溯到它所参与的比较。

        一个集合可以有多个名称，因此这里解析的是名称而非身份：指向同一成员的两个名称都可解析到它；取代其中一个名称的代次，
        不会使另一个名称失效。
        """
        with closing(sqlite3.connect(_candidate_set_root(study) / "run_log" / "registry.db")) as db:
            bindings = name_bindings(db, name)
            heads = _live_heads(bindings)
            if len(heads) != 1:
                # 统计末代而不是行数。某个名称的每一代都是一个绑定，因此统计行数会把已退役的代次报告为当前身份，
                # 并使读取方误以为解析后的名称存在歧义。相应地，应统计绑定而非 `candidate_sets` 行：
                # 指向最初以另一名称写入的集合的名称没有自己的身份行，按行统计会得到零。
                raise ValueError(
                    f"candidate set name {name!r} resolved to {len(heads)} unsuperseded identities"
                )
            head, supersedes = heads[0]
        identity = cls.open(study, head)
        # 返回调用方请求的绑定，而不是身份最初写入时使用的名称。`open` 根据哈希查找，无法知道调用方指的是集合的哪个名称；
        # 因此，与某个输入成员相同的并集会以该输入的名称返回。
        return replace(identity, name=name, supersedes=supersedes)

    @classmethod
    def open(cls, study: Study, set_hash: str) -> CandidateSet:
        """按身份读取一个候选集。

        ``name`` 是该身份首次写入时使用的绑定。按哈希打开集合时，无法知道调用方指的是它的哪个名称；此处返回的是注册表在
        身份行中记录的那个名称。若名称本身很重要，应使用 :meth:`one` 读取。
        """
        db_path = _candidate_set_root(study) / "run_log" / "registry.db"
        with closing(sqlite3.connect(db_path)) as db:
            row = db.execute(
                "SELECT name, member_kind, comparison_contract_json, supersedes_hash "
                "FROM candidate_sets WHERE set_hash = ?",
                (set_hash,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown candidate set {set_hash!r}")
            members = tuple(
                value[0]
                for value in db.execute(
                    "SELECT member_hash FROM candidate_set_members WHERE set_hash = ? "
                    "ORDER BY ordinal",
                    (set_hash,),
                ).fetchall()
            )
        return cls(study, set_hash, row[0], row[1], members, json.loads(row[2]), row[3])

    def extend(
        self, name: str, members: Iterable[Result], *, supersedes: str | None = None
    ) -> CandidateSet:
        """以 *name* 为新集合命名，并沿用此集合的成员。

        *supersedes* 指明此集合要取代的 *name* 代次；若该名称下已有代次，就必须提供此值——没有它，``create`` 会拒绝在
        当前有效名称下写入不同的集合。扩展操作正是在这种情况下发生：上游结果变化后重新运行该阶段，会在同一名称下产生不同成员；
        若无法传入被取代的哈希，Notebook 就无法说明要取代哪一代。
        """
        existing = [Result.open(self.study, member_hash) for member_hash in self.members]
        return self.create(
            self.study,
            name,
            [*existing, *members],
            comparison_contract=self.comparison_contract,
            supersedes=supersedes,
        )

    def best_validation_sharpe(self) -> Result:
        """在此不可变回测集合中以确定性方式选择。"""
        hashes = self._ranked_validation_hashes()
        return Result.open(self.study, hashes[0])

    def ranked_validation_sharpe(self, *, limit: int | None = None) -> tuple[Result, ...]:
        """返回完整成员，按验证集 Sharpe 排序；并列时按身份打破平局。"""
        if limit is not None and limit < 1:
            raise ValueError("validation Sharpe ranking limit must be positive")
        hashes = self._ranked_validation_hashes()
        selected = hashes[:limit] if limit is not None else hashes
        return tuple(Result.open(self.study, result_hash) for result_hash in selected)

    def _ranked_validation_hashes(self) -> tuple[str, ...]:
        """按验证集 Sharpe 排序此集合的成员，并以身份打破平局。

        过去，Sharpe 为 null 只有一种含义——运行未经测量——因此下方通过行数检查拒绝整个集合就是完整的正确处理方式。
        破产停止机制又赋予 null 第二种含义：权益降至零的路径会有意将 sharpe、sortino、calmar、omega、stability 和
        tail_ratio 登记为 null，因为该机制正是为了防止对破产路径排序。因此，原有拒绝逻辑开始在它本应保护的情形下触发。

        `ruin` 列用于区分这两种情况；破产成员必须能通过筛选，而不能仅仅被排到末尾：下方会将行数与成员数核对，
        因此若成员被筛除，集合仍会像以前一样遭到拒绝。

        * ``ruin = 1.0`` 表示破产。排在最后，不会胜过任何成员，也不会由 `best_validation_sharpe` 选中。
          但它不会使整个集合失效：若一次 sweep 有一个破产成员和十一个未破产成员，后十一个仍能得到正确排名。
        * Sharpe 为 null 且无破产标记表示未经测量。与之前一样，拒绝该成员。

        在 #920 之前写入的注册表没有 `ruin` 列；这不等于其中没有破产成员。对于这类注册表，null 检查仍是完整规则，
        也就是写入这些行时采用的规则。

        `cme_futures/research_workflow.py` 中的 `rank_by_validation_sharpe` 会在 preview 路径应用相同规则，
        两处逻辑必须保持一致。
        """
        if self.member_kind != "backtest":
            raise ValueError("validation Sharpe ranking requires backtest members")
        table = self.study.backtests.table()
        ruined = (
            (pl.col("ruin") == 1.0).fill_null(False) if "ruin" in table.columns else pl.lit(False)  # noqa: FBT003
        )
        rows = (
            table.filter(
                pl.col("backtest_hash").is_in(self.members)
                & (pl.col("split") == "validation")
                & (pl.col("execution_tier") == "canonical")
                & pl.col("stage").is_in(["signal", "allocation", "risk_overlay"])
                & (pl.col("sharpe").is_not_null() | ruined)
            )
            .with_columns(ruined.alias("_ruined"))
            .sort(
                "_ruined",
                "sharpe",
                "backtest_hash",
                descending=[False, True, False],
                nulls_last=True,
            )
        )
        if rows.height != len(self.members):
            raise ValueError("candidate set contains an ineligible selection member")
        if rows.height and bool(rows.get_column("_ruined").all()):
            # 只有当前面存在未破产成员时，把破产成员排在末尾才会保护选择结果。`best_validation_sharpe` 会无条件取首项，
            # 因此若集合中所有成员都已破产，就会返回一个破产策略——这正是 #920 所要防止的结果，也是通过修复 #920 时发现的情形。
            # 此时没有可供选择的成员。
            raise ValueError("candidate set has no solvent member to select")
        if any(not Result.open(self.study, member_hash).complete for member_hash in self.members):
            raise ValueError("candidate set contains an incomplete selection member")
        return tuple(rows.get_column("backtest_hash"))
