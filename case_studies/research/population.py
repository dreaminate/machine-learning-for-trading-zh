from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from case_studies.utils.registry.specs import canonical_json, compute_hash
from case_studies.utils.registry.store import _open_registry, _utc_now

from .contracts import ExecutionTier
from .results import Result

if TYPE_CHECKING:
    import polars as pl

    from .workspace import Study


def _connect(case_dir: Path) -> sqlite3.Connection:
    """读取某案例研究的注册表，并使用其他读取方一致的超时设置。

    Notebook、回填任务和脚本可能同时写入注册表，因此若读取采用 SQLite 默认的五秒超时，即使是普通争用也会抛出
    ``database is locked``。正因如此，``_open_registry`` 将客户端超时设为 120 秒、服务端超时设为 60 秒；
    此处读取面临相同争用，需要相同的等待时间。这里不能直接调用 ``_open_registry``，因为它会执行 schema DDL，
    并创建正在被查询的干净克隆中原本不存在的表。
    """
    db = sqlite3.connect(str(case_dir / "run_log" / "registry.db"), timeout=120.0)
    db.execute("PRAGMA busy_timeout = 60000")
    return db


def retired_prediction_hashes(connection: sqlite3.Connection) -> set[str]:
    """返回后续官方总体已取代的预测身份。

    使用修正后输入重新拟合会产生新的预测身份，并发布一个取代前一代的快照，而不是覆盖它：已退役代次仍保留在
    ``training_runs`` 和 ``prediction_sets`` 中，因为被取代内容的记录是证据，而非垃圾。取代关系记录在上一层的
    ``official_populations`` 表中，因此若读取方直接连接 ``training_runs`` 和 ``prediction_metrics``，
    就无法区分已退役代次与当前代次；在研究只有一行的情况下，会看到两行。

    也不能通过数值区分二者。若重新拟合只改变了一个已声明输入制品——例如将一个特征族从拟合集合移入不变量——
    身份会改变，但计算本身不变，因此两行会有逐位相同的指标。使用 ``max``、``first`` 或 ``ORDER BY created_at``
    都会任意选出一行，看起来却像正确运行。

    **必须按总体名称提出这个问题**，并由 :func:`_retired` 归约；:func:`superseded_members` 也调用它。名称代表一个发布方
    对一个问题给出的答案；若发布该成员的名称已转到后续代次，该成员就算退役。在一个名称内逐个比较成员，因此十个身份中有三个
    在重新拟合后改变，就只退役三个。

    此函数在 2026-10-16 之前采用的是全局判定——被某个名称取代，且没有任何当前名称列出——但这种方法有误。
    :func:`superseded_members` 自 2026-08-25 起记录了原因：同一身份可以合理地列在多个名称下；另一个无关名称冻结的快照，
    也会继续列出其发布方已取代的代次。2026-10-16，在 ``fx_pairs`` 的 tabular_dl 重新拟合之后测量：全局方法返回 180 个
    退役哈希，而按名称的方法返回 252 个；漏掉的 72 个属于已被取代的 TabM 代次，但它们仍列在案例级快照
    ``fx_pairs:validation-predictions`` 中，该快照由 ``13_backtest`` 于九月冻结。因此，此处每个读取方都将该代次排为当前，
    而 fx_pairs 的第 12 章 TabM 单元实际使用的是已退役代次。

    完全未被任何总体列出的哈希并非已退役：没有任何声明如此说明，而且注册表可能包含某个研究从未以名称发布的结果。

    若注册表没有 ``official_populations`` 表，则返回空集合；干净克隆就是这种情况，因为 ``run_log/`` 被 Git 忽略，那里没有
    发布记录。若表存在却缺少归约所需的列，则会报错，而不是报告没有任何内容退役；沿袭信息无法读取与沿袭为空是两种不同答案，
    只有其中一种可安全用于排名。
    """
    declared = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'official_populations'"
    ).fetchone()
    if not declared:
        return set()

    rows: list[tuple[str, str, str | None]] = []
    members: dict[str, set[str]] = {}
    for population_hash, name, supersedes, member_kind, snapshot_json in connection.execute(
        "SELECT population_hash, name, supersedes_hash, member_kind, snapshot_json "
        "FROM official_populations"
    ):
        if member_kind != "prediction":
            continue
        rows.append((population_hash, name, supersedes))
        members[population_hash] = set(json.loads(snapshot_json)["members"])
    return set(_retired(rows, members))


SUPERSEDES_LIVE = "live"
"""用血缘的当前有效代次而非哈希来指定目标的声明。

``SUPERSEDES_*`` 哈希是已提交的常量，却必须等于注册表每次发布都会改变的值，两者无法一直保持一致。
2026-09-11 对已提交内容的测量显示：48 个已声明字面量中，6 个指向 ``create`` 会接受的代次，19 个指向它
已经替代的代次，8 个指向任何血缘都不再持有的代次，5 个指向完全无法定位的哈希。因此，在 48 个案例中，
哈希只有在 6 个案例里固定了被替代的代次；另外 19 个中的值会被 ``create`` 拒绝，而且拒绝发生在拟合完成后的冻结阶段。

``"live"`` 表达了这项声明的真正用途：*本次运行打算扩展以此名称发布的血缘*。这是运行本身的属性，因而不会过时；
它也是声明中唯一无法由 ``create`` 自行推导的部分——解析器调用时已经传入 ``name=``，而前驱哈希只需按该名称查找。
被替代代次的记录由 ``create`` 写入 ``official_populations.supersedes_hash`` 和
``candidate_set_names.supersedes_hash``；读者本来就应从这些字段查看血缘，这项记录从来无法从源码中恢复。

它不会削弱任何拒绝条件。对于本次运行未指定的血缘，成员变化时仍会拒绝，这正是保护逻辑的职责。在干净克隆中，
由于该名称下尚无任何代次，``"live"`` 不会解析出任何对象，因此读者仍会发布第一代。它消除的是这样一种情况：
作者已经指定血缘并打算扩展，却因引用了一个在此期间已经变化的哈希而遭到拒绝。

若作者确知正在替代哪一代，哈希仍然有效，而且是更强的声明。``scripts/check_supersedes_literals.py`` 会报告
已经发生偏移的哈希，并指出可用 ``"live"`` 修复。
"""


def research_name(case_study_id: str, suffix: str, *, scope: str = "") -> str:
    """为一次缩小范围的运行命名已发布制品，并将整条链路隔离开来。

    缩小目录范围的运行不能使用 canonical 名称发布，因为每个名称下的总体不可变，部分快照会被固化成正式总体。
    仅隔离某阶段*写入*的内容还不够。后续阶段若按 canonical 名称解析上游，就会读取完整总体、基于它进行计算，
    再以传入的隔离名称冻结结果——名称表示缩小范围，内容却不是；这比单独出现其中一种错误更糟。若工作区没有 canonical 总体，
    同一运行则会报错；因此，恰恰在总体实际存在的地方，这个缺陷反而不可见。

    写入阶段和读取阶段都会传入相同范围，因此只需一个参数就能隔离链路中的所有名称。不指定范围时，结果与 canonical 名称
    逐字节相同，这使缩小范围的运行可以配置自身而不移动任何已发布总体。

    一个范围标识链路的一次运行，而非其中的某个 Notebook。若每个阶段使用不同范围，每个阶段就会与链路中的其他阶段以及
    canonical 名称相互隔离；于是第二阶段会在第一个阶段从未写入的名称下寻找上游总体。一次缩小范围的运行中，
    每个 Notebook 都必须使用同一范围。
    """
    return f"{scope}:{suffix}" if scope else f"{case_study_id}:{suffix}"


def _preview_is_active(study: Study) -> bool:
    """判断此 study 是否为 preview；查询 study 本身，而非环境变量。

    层级取决于 study 的打开方式，并由 `Study` 保存。此前所有版本都读取 `ML4T_OUTPUT_DIR`，该变量由 `Study.activate` 写入后
    从不清除；但这回答的是“此进程中的某处是否激活了 preview”，而不是“此 study 是否为 preview”。只要一个进程持有两个 study，
    两个答案就可能不同，而且过去两个方向的偏差都出现过。

    不限定范围地读取环境变量，会使某个 preview 之后运行的 canonical study 拿不到已声明哈希。Notebook 随后会重新拟合所有内容，
    并在登记时因未指定前序代次而失败——这正是声明哈希本来要避免的成本。将读取范围限定为 study 自身的输出根目录后，
    又会产生反向问题：与其共享输出根目录、并在之后激活的 canonical study 会清除 `.preview` 标记，于是 preview 被识别为 canonical，
    运行也就遭到拒绝。

    仅靠上述两种读取方式都无法覆盖第三种情形。若案例研究生成目录不是符号链接——CI 检出和所有干净克隆都属于这种情况——
    `open_study` 会通过 `Study.open` 返回隔离 study，而 `Study.open` 会以 canonical 方式激活它。因此隔离 preview 会被标记为 canonical，
    `_refuse_preview_activation` 也不会在 CI 实际执行的唯一路径中触发。无论如何限定环境变量的读取范围，都无法解决这种情况，
    因为根本没有写入供其判断的标记。

    此字段也不是完整判据，因为 `activate` 每次调用都可以指定层级：每个模型适配器都会打开 study，再按运行请求激活相应层级，
    因此当前以 canonical 方式打开的 study 可能正在以 preview 方式写入。此字段回答 study 打开时的用途；当前输出根目录则回答
    它正在以何种方式写入。任一项表明为 preview，就应按 preview 处理；同时还要将根目录与此 study 自己的 preview 目录比较，
    以免另一个 study 的激活状态影响当前判断。
    """
    if study.execution_tier is ExecutionTier.PREVIEW:
        return True
    active = os.environ.get("ML4T_OUTPUT_DIR")
    if not active or study.output_root is None:
        return False
    return Path(active).resolve() == (Path(study.output_root) / ".preview").resolve()


def _refuse_preview_activation(study: Study) -> None:
    """无论当前层级如何，总体都会写入 canonical 注册表。

    这是正确行为——总体按定义属于 canonical——但意味着若 preview 运行到达此处，就会写入共享注册表而非自身工作区。
    下方的成员检查无法发现此问题：总体在成员拟合*之前*生成快照，因此每次查询都会未命中，所有成员都会通过。
    2026-08-16，preview Notebook 测试曾以这种方式在 canonical etfs 注册表中留下包含 28 个成员的总体；
    下一次 canonical 运行因此遭到拒绝，因为同名总体已存在但成员不同。

    调用方也会检查此条件。这里的防护不依赖调用方是否记得检查。
    """
    if _preview_is_active(study):
        raise ValueError(
            "a preview run cannot create an official population: it would be written to the "
            "canonical registry"
        )


@dataclass(frozen=True)
class OfficialPopulation:
    study: Study
    hash: str
    name: str
    member_kind: str
    members: tuple[str, ...]
    supersedes: str | None

    @classmethod
    def create(
        cls,
        study: Study,
        *,
        name: str,
        member_kind: str,
        members: list[str] | tuple[str, ...],
        supersedes: str | None = None,
    ) -> OfficialPopulation:
        study.require_writable()
        _refuse_preview_activation(study)
        if member_kind not in {"training", "prediction", "backtest"}:
            raise ValueError("official population member_kind is not supported")
        normalized = tuple(dict.fromkeys(str(member) for member in members))
        if not normalized or len(normalized) != len(members):
            raise ValueError("official population members must be non-empty and unique")
        for member_hash in normalized:
            try:
                result = Result.open(study, member_hash, include_preview=True)
            except KeyError:
                continue
            if result.kind != member_kind:
                raise ValueError(
                    f"official population member {member_hash} has kind {result.kind}, "
                    f"not {member_kind}"
                )
            if result.execution_tier == "preview":
                raise ValueError(
                    f"preview result {member_hash} cannot enter an official population"
                )
            if (
                member_kind == "backtest"
                and (result.spec().get("decision_artifact") or {}).get("canonical") is False
            ):
                raise ValueError(
                    f"exploratory decision backtest {member_hash} cannot enter an official population"
                )
        snapshot = {
            "schema_version": 1,
            "name": name,
            "member_kind": member_kind,
            "members": list(normalized),
            "supersedes": supersedes,
        }
        population_hash = compute_hash(canonical_json(snapshot))
        db = _open_registry(study.root)
        try:
            latest = db.execute(
                "SELECT population_hash, snapshot_json FROM official_populations WHERE name = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (name,),
            ).fetchone()
            if latest is not None:
                if latest[0] == population_hash:
                    return cls.open(study, population_hash)
                # 总体是以某个名称发布的身份列表；`supersedes` 记录该列表的沿袭关系，并单独存放在相邻字段中。
                # 如果它也放进哈希快照，第二代的哈希就会取决于它取代的代次，因此即使 Notebook 原样重跑，
                # 相同成员也会计算出不同哈希，并被视为发生变化。所有发布第二代的 Notebook 都会声明
                # `SUPERSEDES_POPULATION = ""`，并在说明文字中称该代是首代；这正是读者运行时遇到的失败情形。
                # 按成员匹配会使对已发布列表的重复生成成为空操作，无论调用方声明要取代什么；下方的保护逻辑就只需处理成员列表确实不同的情况。
                published = json.loads(latest[1])
                same_list = published.get("members") == list(normalized)
                if same_list and published.get("member_kind") == member_kind:
                    return cls.open(study, latest[0])
                if supersedes != latest[0]:
                    raise ValueError(
                        f"a changed population named {name!r} must explicitly supersedes "
                        f"{latest[0]}"
                    )
            elif supersedes is not None:
                raise ValueError("first population version cannot supersede another snapshot")
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT INTO official_populations "
                "(population_hash, name, member_kind, snapshot_json, supersedes_hash, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (
                    population_hash,
                    name,
                    member_kind,
                    canonical_json(snapshot),
                    supersedes,
                    _utc_now(),
                ),
            )
            db.executemany(
                "INSERT INTO official_population_members "
                "(population_hash, member_hash, ordinal) VALUES (?,?,?)",
                [
                    (population_hash, member_hash, ordinal)
                    for ordinal, member_hash in enumerate(normalized)
                ],
            )
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
        return cls(study, population_hash, name, member_kind, normalized, supersedes)

    @classmethod
    def one(cls, study: Study, *, name: str) -> OfficialPopulation:
        """按名称解析当前不可变总体，无需传递哈希。

        每个名称会按代次累积快照：使用修正后的估计器参数重新拟合相同配置，会产生不同的预测身份，因此第二次运行会取代第一代，
        而不是覆盖它。所有较早快照仍可按哈希读取，这正是记录沿袭关系的意义；但按名称查询的调用方需要的是当前有效代次。
        它是链中唯一没有被后续代次取代的快照；若同一名称下出现两个这样的快照，说明代次链发生分叉，无法给出可靠答案。
        """
        with _connect(study.root) as db:
            rows = db.execute(
                "SELECT population_hash, supersedes_hash FROM official_populations "
                "WHERE name = ? ORDER BY population_hash",
                (name,),
            ).fetchall()
        superseded = {row[1] for row in rows if row[1] is not None}
        current = [row[0] for row in rows if row[0] not in superseded]
        if len(current) != 1:
            raise ValueError(
                f"official population name {name!r} resolved to {len(current)} current "
                f"identities among {len(rows)} snapshots"
            )
        return cls.open(study, current[0])

    @classmethod
    def open(cls, study: Study, population_hash: str) -> OfficialPopulation:
        with _connect(study.root) as db:
            row = db.execute(
                "SELECT name, member_kind, snapshot_json, supersedes_hash "
                "FROM official_populations WHERE population_hash = ?",
                (population_hash,),
            ).fetchone()
        if row is None:
            raise KeyError(f"unknown official population {population_hash!r}")
        snapshot = json.loads(row[2])
        return cls(
            study,
            population_hash,
            row[0],
            row[1],
            tuple(snapshot["members"]),
            row[3],
        )

    def require_complete(self) -> tuple[str, ...]:
        """检查每个成员是否已登记、类型是否符合声明以及结果是否完整；失败时会指出具体问题。

        成员通过 ``study.results`` 打开，而不是直接调用 ``Result.open``。两者实际是同一调用——``ResultStore.open`` 会转发到它——
        统一入口意味着，若调用方替换了结果存储（字段构建测试正是如此），此处仍会与其他位置得到相同答案。
        """
        failures = []
        for member_hash in self.members:
            try:
                result = self.study.results.open(member_hash)
            except KeyError:
                failures.append(f"{member_hash}:missing")
                continue
            if result.kind != self.member_kind:
                failures.append(f"{member_hash}:kind={result.kind}")
            elif not result.complete:
                failures.append(f"{member_hash}:partial")
        if failures:
            raise ValueError(
                f"official population {self.hash} is incomplete: {', '.join(failures)}"
            )
        return self.members


def population_supersedes(study: Study, *, name: str, declared: str | None) -> str | None:
    """判断是否可以将已声明的总体哈希传给 :meth:`OfficialPopulation.create`。

    Notebook 发布总体后若训练身份发生变化，就必须命名要取代的快照，否则 ``create`` 会拒绝写入。这个哈希属于已提交源码，
    因此同一声明必须在 Notebook 自身无法区分的三种情形中都正确；无条件传入哈希会在其中两种情形下出错。

    - **干净克隆。** ``run_log/`` 被 Git 忽略，因此读者从空注册表开始；注册表通常甚至没有 ``official_populations`` 表，
      此时会抛出 ``OperationalError`` 而非 ``ValueError``。``create`` 会拒绝声称取代某代次的首个版本，因此必须不提供
      声明哈希，让读者的运行发布第一代。这是作者以外的人最常遇到的情形。
    - **重新运行。** 当前有效代次正是此声明生成的，因此 ``current.supersedes == declared``。传入该哈希会重新计算同一快照，
      让 Notebook 解析到已发布的总体，而不会写入新版本。
    - **重新拟合。** 声明指向末代本身，即 ``current.hash == declared``；传入后会在该末代之上发布下一代。

    声明 :data:`SUPERSEDES_LIVE` 在上述三种情形中都会解析到末代，因此这种写法不会过时：其他两种情况都是引用注册表会变化的值。
    干净克隆情形不受影响——上方查询失败，不会提供任何哈希——所以读者仍会发布第一代。

    其他值都会被暂不提供，随后 ``create`` 会拒绝并指出所需哈希；这比此函数自行猜测更妥当。两个匹配条件都不可缺少：
    若只检查第一个，持有第一代的作者声明要发布第二代时就拿不到哈希；若只检查是否存在任何代次，则会使干净克隆中的第二次运行出错，
    因为第一次运行写入的代次自身 ``supersedes`` 为 ``None``，再次传入哈希会写入一个无人要求的新代次。

    缩小范围的运行也会经过此处，无需特殊处理：调用方指定的 ``POPULATION_NAME`` 没有前序代次，因此查询失败，哈希会被暂不提供。
    preview 也一样，其隔离注册表中没有此名称下的代次。
    """
    if not declared:
        return None
    if _preview_is_active(study):
        # 在查询注册表之前作出判断，因为维护者工作树中的 preview 会读取 canonical 注册表。若先查询，就会得到真实代次，
        # 此函数随后提供哈希，而 `run_model_population` 会在首次拟合前直接拒绝运行——"preview populations cannot supersede a snapshot"。
        # preview 永远不会创建官方总体，因此也永远没有可供它取代的快照；该结论不依赖磁盘上的内容。
        return None
    try:
        current = OfficialPopulation.one(study, name=name)
    except (ValueError, KeyError):
        # 此名称下没有代次：若查询没有返回当前快照，`one` 会抛出 `ValueError`；若表中不含指定哈希，`open` 会抛出 `KeyError`。
        return None
    except sqlite3.OperationalError as error:
        if "no such table" not in str(error):
            # 锁超时、I/O 错误和只完成一部分迁移的 schema，都不能证明尚未发布任何内容。若吞掉这些错误，就会不提供哈希；
            # 随后 Notebook 会先花费资源完整重新拟合，最后 `create` 再因没有命名前序代次而拒绝写入。规则与 `_lineage` 相同。
            raise
        return None
    if declared == SUPERSEDES_LIVE:
        # 沿袭由名称标识，因此前序代次应通过查询获得，而不是作为固定字符串写入。参见 `SUPERSEDES_LIVE`：
        # 只有此分支的正确性不会随着注册表发布新内容而过时；只有在上面的干净克隆和 preview 情形已不提供哈希之后，才会到达此处。
        return current.hash
    return declared if declared in (current.supersedes, current.hash) else None


def supersedes_for_run(
    study: Study,
    *,
    population_name: str,
    declared: str | None,
    execution_tier: str,
) -> str | None:
    """解析模型执行运行应传入的 ``supersedes`` 哈希。

    Notebook 会在参数单元格中以字面值声明其发布总体取代了什么：可以是前序代次的哈希，也可以是 :data:`SUPERSEDES_LIVE`，
    用于指向沿袭中的当前代次，而不必写死其哈希。这样原样运行已提交的 ``.py`` 文件时，就会重新计算记录中的总体。
    是否可以传入该字面值由 :func:`population_supersedes` 决定；此函数是模型执行时的入口，并补充该判定无法获取的信息，
    即运行计划采用的层级。

    preview 运行会随工作区丢弃，没有可扩展的沿袭；而 ``run_model_population`` 会拒绝携带哈希的 preview 请求。
    在此处回答该问题，就无需让 Notebook 自行检查层级——阶段规范禁止 Notebook 根据 ``EXECUTION_TIER`` 分支——
    同时也避免查询一个只能返回空结果的注册表。
    """
    if execution_tier != "canonical":
        return None
    return population_supersedes(study, name=population_name, declared=declared)


def _lineage(
    case_dir: Path, member_kind: str
) -> tuple[list[tuple[str, str, str | None]], dict[str, set[str]]]:
    """读取单个注册表的总体沿袭：各个代次及其成员列表。

    使用 ``_open_registry`` 采用的超时设置打开，因为注册表通常会有并发写入；否则短暂锁定也会立即报错，而调用方会把这里的
    任何失败都转成“没有代次退役”，这是整个模块试图避免的静默错误答案。也不能通过 ``_open_registry`` 打开，因为它会
    作为副作用创建数据库和 schema；对于可能合理地不存在的发布根目录，这种读取方式并不妥当。

    文件或表不存在，表示从未写入任何代次；对此应返回空结果，这也是读者干净克隆的常见状态。其他所有 ``OperationalError``
    都应继续抛出：锁超时、I/O 错误和只完成一部分迁移的 schema，都不能证明没有代次退役。
    """
    db_path = case_dir / "run_log" / "registry.db"
    if not db_path.exists():
        return [], {}
    db = _connect(case_dir)
    try:
        try:
            rows = db.execute(
                "SELECT population_hash, name, supersedes_hash FROM official_populations "
                "WHERE member_kind = ?",
                (member_kind,),
            ).fetchall()
        except sqlite3.OperationalError as error:
            if "no such table" not in str(error):
                raise
            return [], {}
        members: dict[str, set[str]] = {}
        for population_hash, member_hash in db.execute(
            "SELECT population_hash, member_hash FROM official_population_members"
        ):
            members.setdefault(population_hash, set()).add(member_hash)
    finally:
        db.close()
    return rows, members


@dataclass(frozen=True)
class RetirementSplit:
    """将候选索引分为发布方仍支持和不再支持的部分。

    两部分都保留来源索引的所有列，因此可以报告已退役部分的详细信息——所属模型族、配置、原本会用于 sweep 的 IC——
    而不是只给出一个无法核对的数量。
    """

    live: pl.DataFrame
    retired: pl.DataFrame


def split_retired_members(
    study: Study,
    index: pl.DataFrame,
    *,
    member_kind: str = "prediction",
    column: str = "prediction_hash",
) -> RetirementSplit:
    """根据每个身份的发布方是否已转向后续版本，将候选索引分开。

    sweep 从注册表目录中构建候选集合，而目录不包含沿袭信息：重新拟合后，上一代仍然完整，在未变化的 schema 版本下仍被标记为当前，
    并且无法与取代它的新一代区分开。若对两代一起选择，不会报错；而是将两倍数量的行一起排序，若已退役身份排名高于当前身份，
    就会占据其位置并被传递给所有下游阶段。

    筛选条件来自 ``superseded_members``，并应用于索引，而不是并入构建索引的查询。把它放在这里，Notebook 才能输出两部分：
    若在加载器内部筛除行，就无法说明哪些行被移除及其原因；而索引在运行之间悄悄缩小，正是此逻辑要防止的问题。

    在同一总体名称下按成员判断退役状态，因此若十个身份中三个在重新拟合后发生变化，就有三个退役、七个仍有效。
    如果没有任何取代关系——例如干净克隆，或某研究只发布过一代——就没有成员退役，索引会原样通过。
    """
    import polars as pl

    if column not in index.columns:
        carried = (
            "no columns at all, so it is an empty result rather than a mis-shaped one"
            if not index.columns
            else f"{sorted(index.columns)}"
        )
        raise ValueError(
            f"candidate index has no {column!r} column, so retirement cannot be decided on it; "
            f"it carries {carried}"
        )
    retired = superseded_members(study, member_kind=member_kind)
    if not retired:
        return RetirementSplit(live=index, retired=index.clear())
    is_retired = pl.col(column).is_in(list(retired))
    return RetirementSplit(live=index.filter(~is_retired), retired=index.filter(is_retired))


def _membership_root(study: Study) -> Path:
    """返回能为此 study 正在读取的行提供总体信息的注册表。

    无论 study 以哪个层级打开，``study.root`` 都是已发布案例目录——``activate`` 会将之后的路径查询重定向到
    ``.preview/<case>``，但刻意不修改 ``root``。因此，preview 下若通过 ``study.root`` 查询成员资格，实际是在询问
    CANONICAL 注册表：本次运行刚拟合的预测是否已发布；答案永远是否。2026-09-05 对 etfs 冒烟链的测量结果表明：
    一个包含 247 个预测集的 preview 工作区与发布集相比，匹配数为零；从 ``13_model_analysis`` 开始的每个阶段都以
    "nothing published to sweep" 或 "no live prediction sets" 为由拒绝运行。六个 Notebook，同一个原因。

    preview 根目录则返回 ``None``，因为它没有声明任何总体，也不能声明总体：:func:`_refuse_preview_activation` 会阻止缩减运行
    发布总体，因为总体按定义属于 canonical。文档所述的 ``None`` 表示“此处无法查询成员资格”，因此调用方会退回到排除集划分，
    并让索引直接通过；测试夹具注册表也会得到相同结果。对于没有被任何总体发布或退役的行，这是唯一诚实的处理方式。

    canonical 行为不变：``storage_root(CANONICAL)`` 等于 ``study.root``。
    """
    if _preview_is_active(study) and not study.read_only:
        return study.storage_root(ExecutionTier.PREVIEW)
    return study.root


def split_unpublished_members(
    study: Study,
    index: pl.DataFrame,
    *,
    member_kind: str = "prediction",
    column: str = "prediction_hash",
) -> RetirementSplit:
    """根据案例研究是否发布了某个身份，将候选索引分开。

    :func:`split_retired_members` 提出的是排除问题——该身份的发布方是否已转向后续版本——这是两个问题中较弱的一个。
    “尚未退役”和“已发布”之间的差别在于从未被任何总体列出的身份：实验拟合、一次性结果，或 Notebook 声明总体之前写入的行。
    没有人取代这些身份，因此排除集会保留它们；基于该集合执行 sweep 排名时，就可能将其中一项传递到所有下游阶段，
    仿佛它就是案例研究正式发布的结果。2026-08-30 对 etfs 注册表的测量结果为：682 个验证预测集中，134 个已被取代，
    498 个已发布；另有 50 个按排除规则仍有效，但没有被任何总体列出。

    因此应先通过 :func:`published_members_at` 查询成员资格，将排除问题作为回退方式，而不是直接作为答案。
    若注册表没有声明总体——例如测试夹具，或该机制出现之前创建的研究——``published_members_at`` 会返回 ``None``，
    表示根本无法查询成员资格。若此时将索引缩减为空，就会拒绝所有候选项；因此应使用排除集划分作为替代，
    让索引像之前一样通过。

    无论采用哪条路径，返回结构都是 :class:`RetirementSplit`，因此调用方仍会输出两部分。在成员资格查询路径中，
    ``retired`` 一侧包含所有未发布的成员，其中也包括从未被列出的行；名称说明了调用方会如何处理这些行，即排除并报告。
    """
    import polars as pl

    if column not in index.columns:
        carried = (
            "no columns at all, so it is an empty result rather than a mis-shaped one"
            if not index.columns
            else f"{sorted(index.columns)}"
        )
        raise ValueError(
            f"candidate index has no {column!r} column, so membership cannot be decided on it; "
            f"it carries {carried}"
        )
    published = published_members_at(_membership_root(study), member_kind=member_kind)
    if published is None:
        return split_retired_members(study, index, member_kind=member_kind, column=column)
    is_published = pl.col(column).is_in(list(published))
    return RetirementSplit(live=index.filter(is_published), retired=index.filter(~is_published))


def superseded_members(study: Study, *, member_kind: str = "prediction") -> frozenset[str]:
    """返回其发布方已转向后续版本的身份。

    下游阶段会询问注册表应该使用哪些结果。一个看似直接的答案是：所有 ``complete`` 为真且 ``identity_status`` 为
    ``"current"`` 的行；但这并没有回答问题。``identity_status`` 来源于 ``identity_version``（``catalog.py``），
    即该行写入时使用的 schema 版本。它只能说明注册表仍理解该行，无法说明该行是否为发布方当前发布的结果；
    后者取决于总体沿袭，并记录在另一张表中。

    在模型 Notebook 重新拟合之前，这两种判断是一致的。重新拟合后，Notebook 会以相同名称发布第二代；第一代成员仍留在注册表中，
    状态仍为完整，且由于 schema 版本未变，仍被标记为当前。若某阶段只依据目录筛选，就会同时 sweep 两代。
    这不会报错：它会成功处理两倍规模的总体，将已退役代次冻结进后续发布内容，下游则继承一个混合了同一问题两种答案的集合。
    这比拒绝运行更糟，因为运行本身看起来没有任何问题。

    因此应查询沿袭。**必须按名称提出问题，名称是关键。** 一个名称代表某个发布方对一个问题给出的答案；其代次链反映发布方
    对该答案的更新。当发布该成员的名称转到后续代次时，该成员就已退役。在同一名称下按成员判断，而非按整代判断：
    若重新拟合改变了十个身份中的三个，就只退役三个；其余七个仍是该名称所发布的内容。

    改为全局判断——“被某人取代，且没有任何当前名称列出”——看起来等价，实际上并不等价，因为同一个身份可以合理地列在多个名称下。
    缩小范围或 preview 运行会冻结当天目录内容的独立快照，并让该快照永久保留在自己的名称下。2026-08-25 在 ``fx_pairs`` 上测量：
    重新拟合 ``tabular_dl`` 后，有 72 个预测集被取代；而前一天冻结的 ``fx_pairs:preflight-baselines`` 仍列出了全部 72 个。
    因此全局方法返回“没有退役项”，sweep 会像不存在此检查一样同时处理两代。无关名称下的过期快照不能让另一个名称已取代的代次重新生效。

    两个注册表都要读取，并遵循 :class:`PredictionCatalog` 叠加它们的顺序。工作区 study 会显示发布版中的行，而这些行不在工作区注册表中；
    它们的沿袭信息保存在发布版注册表中——``Study.open`` 不会复制该信息。若此处只读取 ``study.root``，就会返回“没有退役项”，
    因为工作区的 ``official_populations`` 表虽 schema 完整，却为空；这会通过另一条路径再次让筛选成为空操作。总体哈希基于内容寻址，
    因此两个注册表中相同的代次就是同一个代次，合并方式应为取并集，而不是确定优先级。

    并集还必须包含 ``supersedes`` 关系边。两个根目录在常见情形而非罕见情形下会不一致：作者将工作区注册表复制到发布根目录后再重新拟合，
    会使发布根目录仍将 A 视为未被取代的末端，而工作区已经记录 A -> B。**过期根目录不是 A 仍在发布的独立证据。**
    它只是同一内容寻址链的旧副本；取代关系是单调的——只会增加，不会撤回——因此只要任一根目录表明某哈希已被取代，它就已被取代。
    若分别在每个根目录判断末端并保留任一根目录中的末端，滞后的根目录就会否决它所知名称下的所有退役判断；每次发布后都会如此，
    目录也会继续把 A 代的行叠加进工作区。
    """
    rows: list[tuple[str, str, str | None]] = []
    members: dict[str, set[str]] = {}
    roots = [study.release_case_root]
    if not study.read_only and study.root != study.release_case_root:
        roots.append(study.root)
    seen_populations: set[str] = set()
    for root in roots:
        root_rows, root_members = _lineage(root, member_kind)
        for row in root_rows:
            if row[0] in seen_populations:
                continue
            seen_populations.add(row[0])
            rows.append(row)
        for population_hash, member_hashes in root_members.items():
            members.setdefault(population_hash, set()).update(member_hashes)
    return _retired(rows, members)


def _retired(
    rows: list[tuple[str, str, str | None]], members: dict[str, set[str]]
) -> frozenset[str]:
    """将一个或多个注册表的沿袭信息归约为其发布方已转向后续版本的成员。

    此逻辑从 :func:`superseded_members` 中拆出，使按根目录调用的函数可以复用同一归约，而不是再维护一个副本。
    下方按名称、按成员比较的逻辑很容易被错误改写；上方模块文档字符串已说明全局判断和整代判断为何看似等价、实则不同，
    因此这里应只有一份实现。
    """
    if not any(row[2] is not None for row in rows):
        return frozenset()

    by_name: dict[str, list[tuple[str, str | None]]] = {}
    for population_hash, name, supersedes in rows:
        by_name.setdefault(name, []).append((population_hash, supersedes))

    retired: set[str] = set()
    for generations in by_name.values():
        superseded = {supersedes for _, supersedes in generations if supersedes is not None}
        if not superseded:
            continue
        # 此名称仍支持的各个代次。通常只有一个；若代次链发生分叉，就会留下多个末端。取并集是保守的处理方式——
        # 只要仍有某个末端列出某成员，该成员就尚未退役，因此分叉只会导致少报退役成员。
        in_force: set[str] = set()
        for population_hash, _ in generations:
            if population_hash not in superseded:
                in_force |= members.get(population_hash, set())
        for population_hash in superseded:
            retired |= members.get(population_hash, set()) - in_force
    return frozenset(retired)


def published_population_names_at(
    case_dir: str | Path, *, member_kind: str = "prediction"
) -> frozenset[str]:
    """返回此注册表曾发布过的所有总体名称，无论它们当前有效还是已被取代。

    读取方需要先回答这个问题，才能解释一个无法解析的名称。若结果为空，表示注册表根本没有声明总体——例如测试夹具，
    或总体机制出现之前写入的注册表；此时只能依据目录准入性作比较，虽然结论较弱，但仍可陈述。若结果非空，表示注册表确实声明过总体；
    那么在*该注册表*中无法解析的名称就意味着沿袭关系损坏，而不是机制尚不存在。

    若两种情况都只回答“名称无法解析”，就无法区分它们；但二者需要相反的处理：继续运行并说明情况，或拒绝运行。
    """
    rows, _ = _lineage(Path(case_dir), member_kind)
    return frozenset(name for _, name, _ in rows)


def published_members_at(
    case_dir: str | Path, *, member_kind: str = "prediction"
) -> frozenset[str] | None:
    """返回此注册表中所有总体名称当前支持的成员。

    这是 :func:`superseded_members_at` 的正向对应项。“未退役”和“已发布”是两个不同集合；只有后者能回答*哪些结果可以报告*：
    从未被任何总体列出的预测没有被任何人取代，因此排除集会保留它，而成员资格集合不会。若读取方按排除集排名，
    就可能显示案例研究从未发布过的实验结果。

    若注册表根本没有声明总体——例如测试夹具，或该机制出现前写入的注册表——则返回 ``None``。这不表示存在空总体，
    而是说明此处无法查询成员资格；调用方应退回到目录准入性判断并说明原因，而不应将每个查询都缩减为空。

    若代次链分叉，会留下多个末端；与 :func:`_retired` 一样，应对这些末端取并集，这样分叉只会多纳入成员，
    不会悄悄丢掉仍有效的成员。

    然后还要根据退役成员缩减该并集，这是必须的：名称彼此独立，因此下游总体——例如回测集合或候选集——可能仍列出一个预测，
    但生成它的*模型*总体已经通过重新拟合取代了它。若只取并集，下游列表就会让已被其发布方取代的身份重新出现；
    :func:`superseded_members` 正是为了防止这种读取方式。某成员须同时满足“仍被某个末端列出”和“未被任何发布方取代”，
    才能回答“是否可以报告”。
    """
    rows, members = _lineage(Path(case_dir), member_kind)
    if not rows:
        return None
    by_name: dict[str, list[tuple[str, str | None]]] = {}
    for population_hash, name, supersedes in rows:
        by_name.setdefault(name, []).append((population_hash, supersedes))
    published: set[str] = set()
    for generations in by_name.values():
        superseded = {s for _, s in generations if s is not None}
        for population_hash, _ in generations:
            if population_hash not in superseded:
                published |= members.get(population_hash, set())
    return frozenset(published - _retired(rows, members))


def superseded_members_at(
    case_dir: str | Path, *, member_kind: str = "prediction"
) -> frozenset[str]:
    """:func:`superseded_members`，用于调用方已解析的案例目录。

    下游 Notebook 通过 ``prediction_rows_at`` 读取行时，会刻意避免打开 ``Study``：``Study.open`` 的每个分支都会调用
    ``activate()``，将 Notebook 后续操作重定向到激活时选中的注册表。在此处通过 ``Study`` 查询沿袭会再次引入相同问题，
    并会查询与当前筛选行不同的注册表——这样构造出来的退役集和目录必然不一致，连接也就失去意义。

    这里只读取一个根目录，因为调用方指定了它。:func:`superseded_members` 会合并发布根目录和工作区根目录，因为 ``Study``
    会合法地叠加二者的内容，而且任一根目录中已被取代的哈希都视为已取代；但若调用方只解析了一个目录，它查询的就是该目录的注册表，
    也正是 ``prediction_rows_at`` 读取的注册表。
    """
    rows, members = _lineage(Path(case_dir), member_kind)
    return _retired(rows, members)
