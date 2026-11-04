"""回测地址存在哪里，以及地址现在是否仍可解析。

重映射会更改 ``backtest_runs.backtest_hash``，而不重新计算任何内容，因此验收依据不是重新
运行计算得到某个数字，而是同时核查注册表和文件系统的两个问题：

1. 迁移前可解析的每条引用，迁移后是否仍可解析？
2. 每一行是否都有制品目录？每个制品目录是否都有对应行？

两个问题都必须检查；第二个还必须按两个方向分别计数。2026-09-14 的重映射在迁移后提交
干净，但实际造成了 37,484 条引用失效，因为 ``PRAGMA foreign_key_check`` 只会如实报告
列级引用；十处保存回测地址的位置中，有四处没有外键，其中两处还是列级检查无法看到的
JSON 文档。随后恢复注册表时却把每个制品目录都保留为改名后的状态。只看数据库的检查都
认为回滚已完成，但实际有 2,365 行没有目录、2,365 个目录没有对应行。两边数量相同，说明
发生的是改名而非数据丢失；此前没有检查会检查这一点。

因此，此处的位置清单是*动态推导*的，而非手工列出。
:func:`hash_bearing_sites` 会读取 schema，并检查每个文本列是否包含注册地址，因此也能涵盖
本模块编写之后才加入的表。静态清单做不到这一点。

读取注册表始终是只读操作：这些文件由多个流程共享，运行期间有两条风险工作流会向其写入。
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

# 导入 schema 读取器而不复制实现，避免两处逻辑逐渐偏离。`fold_renumbering` 是本包已有
# 此类数据结构的迁移实现。
from .fold_renumbering import _table_columns, _tables
from .specs import (
    _DEFAULT_ELIDED_CONFIG_KEYS,
    _hashable_strategy_spec,
    _is_engine_default,
    backtest_hash_from_hashable,
    backtest_hash_from_parts,
)

__all__ = [
    "Bijection",
    "DanglingCount",
    "HashSite",
    "Merge",
    "RekeyPlan",
    "Row",
    "dangling_references",
    "declared_identities",
    "directory_bijection",
    "hash_bearing_sites",
    "open_readonly",
    "plan_backtest_rekey",
    "prove_merge",
    "pre_elision_hash",
    "read_rows",
    "referential_regressions",
    "registered_addresses",
]

#: 此注册表族声明的每个身份均由 12 位十六进制字符组成。此长度至关重要：
#: ``cohort_metrics.member_digest`` 是对成员地址计算的 sha256 摘要；若模式同时接受
#: 12 至 64 位，就会把这个派生值识别为引用，并误报为失效。按下方边界规则，64 位十六进制
#: 字符串中不会包含完整的 12 位令牌，因此两者能够区分。
IDENTITY_WIDTH = 12

_IDENTITY_TOKEN = re.compile(rf"(?<![0-9a-f])[0-9a-f]{{{IDENTITY_WIDTH}}}(?![0-9a-f])")

#: 用于*声明*身份而非引用身份的列。此类列中的值不是引用，因此不会失效。
_DECLARING_COLUMNS: tuple[tuple[str, str], ...] = (
    ("backtest_runs", "backtest_hash"),
    ("training_runs", "training_hash"),
    ("prediction_sets", "prediction_hash"),
    ("candidate_sets", "set_hash"),
    ("official_populations", "population_hash"),
    ("decision_artifacts", "decision_hash"),
    ("causal_runs", "causal_hash"),
)

#: 保存类似哈希的文本、但该文本并非注册表身份的列，因此其中的令牌无法解析并不说明任何问题。
#: ``official_populations.name`` 在该总体据以生成的预测哈希旁，还包含 git commit 前缀
#:（一个 ``g`` 后跟 12 位十六进制字符）。这些列与其他列一样报告，而不会被隐藏：门槛比较
#: 每列的前后差值，因此恒定的多计数不会掩盖新失效的引用；隐藏某列则意味着不再监测该位置。

#: 不属于回测地址的制品子目录。隔离目录有意排除在一一对应检查之外：它是合并地址冲突
#: 后留下的目录；若将其纳入统计，就会把已成功的合并误报为迁移失败。
QUARANTINE_DIRNAME = ".quarantine"

#: 两份制品最多可以有多大差异仍被视为同一结果。浮点求和不满足结合律，因此相同计算以不同
#: 顺序归约时，结果会相差一至两个 ulp；九个注册表中，在约 0.05 的数值上观察到的差异
#: 为 5.6e-17。该容差足以吸收这种误差，同时远小于不同运行之间的差异：实测收益上的最小
#: 真实差异为 0.4。
_ARTIFACT_ATOL = 1e-12
_ARTIFACT_RTOL = 1e-9


@contextmanager
def open_readonly(registry: Path | str) -> Iterator[sqlite3.Connection]:
    """只读打开注册表，并在退出时关闭连接。

    使用上下文管理器而不是直接返回连接，因为 ``sqlite3.Connection.__exit__`` 只会结束事务，
    不会关闭连接。这些注册表由多个流程共享，其中两个目前有其他进程持续写入；扫描全部九个注册
    表时，不能将十八个文件描述符及其 WAL 映射留到垃圾回收器处理。
    """
    db = sqlite3.connect(f"file:{Path(registry)}?mode=ro", uri=True)
    try:
        yield db
    finally:
        db.close()


def declared_identities(db: sqlite3.Connection) -> dict[str, set[str]]:
    """按身份所属表，返回该注册表声明的所有身份。

    此注册表中不存在的表返回空集合，而不抛出异常，因为这九个规范注册表是在数月间陆续创建的，
    并非每个都包含所有表。
    """
    owned: dict[str, set[str]] = {}
    present = set(_tables(db))
    for table, column in _DECLARING_COLUMNS:
        if table not in present or column not in _table_columns(db, table):
            owned[table] = set()
            continue
        owned[table] = {
            str(row[0]) for row in db.execute(f'SELECT "{column}" FROM "{table}"') if row[0]
        }
    return owned


def registered_addresses(db: sqlite3.Connection) -> set[str]:
    """返回 ``backtest_runs`` 当前保存的地址。"""
    return declared_identities(db)["backtest_runs"]


@dataclass(frozen=True)
class HashSite:
    """保存至少一个已登记回测地址的 ``(table, column)``。"""

    table: str
    column: str
    #: 这些值本身就是地址，不包含其他内容。
    bare: int
    #: 这些值是包含地址的文档，列级改写无法触及其内部地址。
    embedded: int

    @property
    def total(self) -> int:
        return self.bare + self.embedded

    @property
    def is_document(self) -> bool:
        return self.embedded > 0


def hash_bearing_sites(
    db: sqlite3.Connection, addresses: Iterable[str] | None = None
) -> list[HashSite]:
    """通过查询而非手动列举，找出保存已登记回测地址的所有列。

    *addresses* 默认为 ``backtest_runs`` 声明的地址。也可传入其他地址集合，以只检查某个
    子集，例如迁移计划要移动的行。

    声明地址的列本身会排除在外：``backtest_runs.backtest_hash`` 是地址本身所在的位置，
    而非对地址的引用。
    """
    wanted = set(addresses) if addresses is not None else registered_addresses(db)
    if not wanted:
        return []
    declared = set(_DECLARING_COLUMNS)
    sites: list[HashSite] = []
    for table in _tables(db):
        for column in _table_columns(db, table):
            if (table, column) in declared:
                continue
            bare = embedded = 0
            for (value,) in _text_values(db, table, column):
                if value in wanted:
                    bare += 1
                elif len(value) > IDENTITY_WIDTH and set(_IDENTITY_TOKEN.findall(value)) & wanted:
                    embedded += 1
            if bare or embedded:
                sites.append(HashSite(table=table, column=column, bare=bare, embedded=embedded))
    return sites


@dataclass(frozen=True)
class DanglingCount:
    """统计单列中有多少个值指向注册表未保存的身份。"""

    table: str
    column: str
    count: int


def dangling_references(db: sqlite3.Connection) -> dict[tuple[str, str], int]:
    """按列统计有多少个值指向任何声明表都未保存的身份。

    此处按值统计，而非按 schema 列统计：回测地址涉及的十处位置中，有两处是 JSON 文档；
    2026-09-14 那次运行漏掉的四处位置都没有外键。

    **统计地址出现次数，而非行数。** 对于文档中的失效引用，每次出现都计数；同一地址出现
    两次就计两次。若按行计数，无论某行有一个还是四十个失效成员都只计一次，因此即使某个快照
    已有失效引用，迁移又在其中造成三十九条引用失效，行数也不会变化——而本检查正是为了检测
    这两列中的问题，并不检查其他内容。按出现次数而非不同地址计数，是因为前后两边都以相同
    方式计算差值；快照中的重复成员本身也是必须继续可解析的引用。

    **该数值只有作为差值才有意义。** 健康的注册表也会按设计保留失效引用：被替代的总体代际会
    将旧成员列表作为历史保留，而在扫描完成前发布的总体会引用尚不存在的成员。因此，迁移要回答
    的问题是计数是否增加；这由 :func:`referential_regressions` 判断。
    """
    known: set[str] = set()
    for owned in declared_identities(db).values():
        known |= owned
    declared = set(_DECLARING_COLUMNS)
    counts: dict[tuple[str, str], int] = {}
    for table in _tables(db):
        for column in _table_columns(db, table):
            if (table, column) in declared:
                continue
            dangling = 0
            for (value,) in _text_values(db, table, column):
                if len(value) == IDENTITY_WIDTH:
                    if _IDENTITY_TOKEN.fullmatch(value) and value not in known:
                        dangling += 1
                else:
                    dangling += sum(
                        1 for token in _IDENTITY_TOKEN.findall(value) if token not in known
                    )
            if dangling:
                counts[(table, column)] = dangling
    return counts


def referential_regressions(
    before: dict[tuple[str, str], int], after: dict[tuple[str, str], int]
) -> dict[tuple[str, str], tuple[int, int]]:
    """返回失效引用数增加的列，格式为 ``{site: (before, after)}``。

    结果为空表示此前可解析的引用目前仍全部可解析。迁移必须满足的是这一条件，而非失效引用
    的绝对计数为零。
    """
    return {
        site: (before.get(site, 0), count)
        for site, count in after.items()
        if count > before.get(site, 0)
    }


@dataclass(frozen=True)
class Bijection:
    """判断 ``backtest_runs`` 与 ``run_log/backtest/`` 中的地址集合是否完全相同。"""

    rows: int
    directories: int
    rows_without_directory: tuple[str, ...]
    directories_without_row: tuple[str, ...]

    @property
    def exact(self) -> bool:
        return not self.rows_without_directory and not self.directories_without_row


def directory_bijection(case_dir: Path | str, *, registry: Path | str | None = None) -> Bijection:
    """分别统计没有制品目录的行数，以及没有对应行的制品目录数。

    2026-09-15 的故障正是因为只统计一个方向才未被发现：注册表的 ``integrity_check`` 通过，
    失效成员计数为零，但每个制品目录都使用了没有行记录的名称。两个方向的计数对称，也据此确认
    原因是重命名而非数据丢失，因此即使两项计数都为零，也一并报告。
    """
    root = Path(case_dir)
    db_path = Path(registry) if registry is not None else root / "run_log" / "registry.db"
    with open_readonly(db_path) as db:
        rows = registered_addresses(db)
    backtests = root / "run_log" / "backtest"
    directories = (
        {
            entry.name
            for entry in backtests.iterdir()
            if entry.is_dir() and not entry.name.startswith(".")
        }
        if backtests.exists()
        else set()
    )
    return Bijection(
        rows=len(rows),
        directories=len(directories),
        rows_without_directory=tuple(sorted(rows - directories)),
        directories_without_row=tuple(sorted(directories - rows)),
    )


def _text_values(db: sqlite3.Connection, table: str, column: str) -> list[tuple[str]]:
    """返回单列中每个非空字符串；若无法读取该列，则不返回任何内容。"""
    try:
        return [
            (row[0],)
            for row in db.execute(f'SELECT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL')
            if isinstance(row[0], str)
        ]
    except sqlite3.Error:
        return []


# --------------------------------------------------------------------------------------
# 规划地址重映射
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """一条 ``backtest_runs`` 记录，包含其存储地址和根据内容计算的地址。"""

    address: str
    computed: str
    prediction_hash: str
    created_at: str
    stage: str | None
    digests: dict[str, str]
    spec: dict

    @property
    def moved(self) -> bool:
        return self.computed != self.address


@dataclass(frozen=True)
class Merge:
    """两个或更多记录计算出同一地址时，判断它们是否可以合并。

    ``proved`` 是完整的准入条件。只有当两个记录在当前哈希算法下携带相同规格，且省略默认项
    的证据表明规格未变、仅哈希算法发生变化时，目标地址才会被占用；因此已占用的目标应当对应
    字节完全相同的副本。若不满足这一点，就意味着两个真正不同的结果占用了同一地址。这属于
    哈希算法问题，不由本迁移处理。
    """

    target: str
    survivor: str
    retired: tuple[str, ...]
    proved: bool
    reason: str


@dataclass(frozen=True)
class RekeyPlan:
    """说明重映射会如何处理某个注册表，以及是否允许执行。"""

    case_study: str
    rows: int
    reachable: int
    #: 对每条迁移或保留的记录，存储地址 -> 根据该记录计算出的地址
    mapping: dict[str, str]
    merges: tuple[Merge, ...]
    #: 当前哈希器和省略默认值之前的哈希器都无法解释的地址
    unexplained: tuple[str, ...]
    #: 重映射将要读取或写入、但已在此注册表中作为其他类别身份使用的地址；既包括将被腾出的旧地址，
    #: 也包括即将生成的新地址
    namespace_clashes: tuple[str, ...] = ()

    @property
    def moved(self) -> int:
        return self.rows - self.reachable

    @property
    def occupied(self) -> int:
        return len(self.merges)

    @property
    def refusals(self) -> tuple[str, ...]:
        """列出该注册表无法迁移的原因，每种原因一行。

        按原因归组，而不逐个冲突列出：``sp500_equity_option_analytics`` 有 134 个冲突因同一原因
        被拒绝，``us_firm_characteristics`` 有 81 个冲突被拒绝；如果将 215 行相同信息逐一展开，
        可能就会掩盖其他注册表中唯一一条不同的拒绝原因。
        """
        by_reason: dict[str, list[str]] = {}
        for merge in self.merges:
            if not merge.proved:
                by_reason.setdefault(merge.reason, []).append(merge.target)
        reasons = [
            f"{len(targets)} collisions refused, {reason}, first at "
            f"{', '.join(sorted(targets)[:2])}"
            for reason, targets in sorted(by_reason.items())
        ]
        if self.unexplained:
            reasons.append(
                f"{len(self.unexplained)} rows are stored at an address neither today's hasher "
                f"nor the pre-elision one computes, first {self.unexplained[0]}"
            )
        if self.namespace_clashes:
            reasons.append(
                f"{len(self.namespace_clashes)} addresses the re-key would move from or onto "
                f"are already an identity of another kind here, first "
                f"{self.namespace_clashes[0]}"
            )
        return tuple(reasons)

    @property
    def skipped(self) -> bool:
        """只要有一项拒绝原因，整个注册表就会跳过，不会只迁移其中一部分。"""
        return bool(self.refusals)


def pre_elision_hash(prediction_hash: str, spec: dict) -> str:
    """在引擎默认配置键停止参与哈希前，由 *spec* 计算出的地址。

    ``_DEFAULT_ELIDED_CONFIG_KEYS`` 只移除取值等于引擎默认值的键，因此修复前的视图就是在
    当前视图中仅放回这些键。用此方式重新计算 6,841 条已移动记录，其中 6,841 条均得到原存储
    地址；这证明规格未变，变化的是哈希算法。
    """
    hashable = _hashable_strategy_spec(spec)
    stored_config = spec.get("backtest_config")
    hashable_config = hashable.get("backtest_config")
    if isinstance(stored_config, dict) and isinstance(hashable_config, dict):
        for (section, key), default in _DEFAULT_ELIDED_CONFIG_KEYS:
            block = stored_config.get(section)
            if isinstance(block, dict) and key in block and _is_engine_default(block[key], default):
                hashable_config.setdefault(section, {})[key] = block[key]
    return backtest_hash_from_hashable(
        prediction_hash, hashable, identity_version=spec.get("identity_version")
    )


def read_rows(db: sqlite3.Connection) -> list[Row]:
    """返回每条 ``backtest_runs`` 记录及其存储规格按当前算法算出的地址。"""
    db.row_factory = sqlite3.Row
    rows: list[Row] = []
    for record in db.execute(
        "SELECT backtest_hash, prediction_hash, spec_json, stage, created_at, "
        "artifact_digests_json FROM backtest_runs"
    ):
        spec = json.loads(record["spec_json"]) if record["spec_json"] else {}
        digests = (
            json.loads(record["artifact_digests_json"]) if record["artifact_digests_json"] else {}
        )
        rows.append(
            Row(
                address=record["backtest_hash"],
                computed=backtest_hash_from_parts(record["prediction_hash"], spec),
                prediction_hash=record["prediction_hash"],
                created_at=record["created_at"],
                stage=record["stage"],
                digests=digests,
                spec=spec,
            )
        )
    return rows


def _frames_agree(left: Path, right: Path) -> bool | None:
    """判断两个制品文件中的数值是否相同；若文件无法读取，则返回 ``None``。

    比较的不只是数值本身：空值按空值比较，不会视为数字。

    字节并非合适的比较单位。``us_firm_characteristics`` 的 81 组地址冲突中，有 47 组只在
    浮点数最后一位不同——110 个数值中的4个出现了 0.05365977120707852 和 ...854
    这样的差异——原因是浮点求和结果会随归约顺序变化。这实际上是同一结果写入了两次，但摘要
    比较会将其视为两个结果。非数值列仍须完全匹配：即便权重非常接近，只要证券代码或时间戳不同，
    就是不同的运行。
    """
    try:
        import polars as pl

        first, second = pl.read_parquet(left), pl.read_parquet(right)
    except Exception:
        return None
    if first.schema != second.schema or first.height != second.height:
        return False
    for column, dtype in first.schema.items():
        a, b = first[column], second[column]
        if dtype.is_float():
            # 先单独处理空值。`null - 0.49` 为 null，`null > tolerance` 也为 null，且 `.any()` 会
            # 跳过 null；因此若只进行容差检查，就会把缺失值和存在的值都视为一致——这恰恰是差别最大之处。
            missing = a.is_null()
            if not missing.equals(b.is_null()):
                return False
            gap = (a - b).abs()
            tolerance = _ARTIFACT_ATOL + _ARTIFACT_RTOL * b.abs()
            # 仅当两侧都为空时，比较结果才是 null；上方已说明这种情况视为一致。其他情况都会得到
            # 实际比较结果。
            if bool((gap > tolerance).fill_null(False).any()):
                return False
        elif not a.equals(b):
            return False
    return True


def _artifacts_agree(members: list[Row], artifact_root: Path) -> tuple[bool, str]:
    """逐个按数值而非摘要比较每个成员记录的所有制品。"""
    first = members[0]
    for name in sorted(first.digests):
        reference = artifact_root / first.address / name
        for member in members[1:]:
            verdict = _frames_agree(reference, artifact_root / member.address / name)
            if verdict is None:
                return False, f"the colliding rows hold different artifacts ({name} unreadable)"
            if not verdict:
                return False, f"the colliding rows hold different numbers in {name}"
    return True, ""


def prove_merge(members: list[Row], *, artifact_root: Path | None = None) -> tuple[bool, str]:
    """判断这些记录的两个地址是否对应同一个结果。

    必须满足两项相互独立的相等条件，而且每项都要比较完整内容，不能只比较键的数量：
    ``us_firm_characteristics`` 只记录两个制品摘要，其他注册表记录六个；如果检查只要求六个，
    该检查就会因永远无法触发而形同虚设。

    摘要相同即可判定相同。若摘要不同且提供了 *artifact_root*，则按数值比较文件，因为这九个
    注册表中既有末位浮点噪声，也有真实的结果差异，摘要无法区分二者。若未提供 *artifact_root*，
    摘要不同时就拒绝合并；这是保守的处理方式，也是没有制品目录的调用方所能获得的判断。
    """
    first = members[0]
    if not first.digests or any(not member.digests for member in members):
        return False, "a row in the collision records no artifact digests"
    if any(set(member.digests) != set(first.digests) for member in members):
        return False, "the colliding rows record different artifact names"
    reference = _hashable_strategy_spec(first.spec)
    if any(_hashable_strategy_spec(member.spec) != reference for member in members[1:]):
        return False, "the colliding rows hold different specs after the elided keys are stripped"
    if any(member.digests != first.digests for member in members):
        if artifact_root is None:
            return False, "the colliding rows hold different artifacts"
        agree, reason = _artifacts_agree(members, artifact_root)
        if not agree:
            return False, reason
    return True, ""


def _touched_addresses(mapping: Mapping[str, str], merges: Iterable[Merge]) -> set[str]:
    """返回地址重映射两侧的全部地址，即迁移读取和写入的地址。"""
    touched = set(mapping) | set(mapping.values())
    for merge in merges:
        if merge.proved:
            touched.add(merge.target)
            touched.update(merge.retired)
    return touched


def plan_backtest_rekey(case_dir: Path | str, *, registry: Path | str | None = None) -> RekeyPlan:
    """对每行进行分类，并证明冲突可合并，否则拒绝；不写入任何内容。

    地址冲突时保留 ``created_at`` 最早的记录：``candidate_set_members``、
    ``official_population_members`` 和引用表当前都指向该记录；已发布结果的
    ``notebook`` 与 ``git_commit`` 来源信息也溯源到该记录。冲突两侧哪一条较新并不固定——
    在 ``nasdaq100_microstructure`` 的 106 组冲突中，当前已占用目标地址的记录每次都是较新的；
    而此处拒绝迁移的两个注册表中，较早的记录才是这一侧。因此，规则以 ``created_at`` 为准，
    而不取决于记录恰好占用了哪个地址。

    若重映射要移出的旧地址或生成的新地址已经被其他类别的身份使用，就拒绝迁移该注册表。
    ``official_population_members.member_hash`` 是多态字段：在 ``etfs``、
    ``nasdaq100_microstructure`` 和 ``us_firm_characteristics`` 中保存预测哈希；在
    ``crypto_perps_funding`` 中则同时保存 4,882 个回测地址和 777 个预测哈希。重映射时通过
    匹配已存储值来改写引用位置，即 ``SET col = new WHERE col = old``。

    两侧地址都会检查，且失效方式不同。被腾出的旧地址若同时是预测哈希，会造成静默错误：改写后，
    原预测引用变成回测引用，下游无法发现。新生成的地址若同时是预测哈希，则两类身份会共用同一个值，
    下一次迁移读取到的是别名而非引用。

    目前九个注册表中的六个身份声明命名空间都与回测地址不重叠，迁移两侧也均未冲突。但每次运行
    都会重新检查，而不沿用这一结论：重映射可能生成扫描时尚不存在的新地址，且有两条流程会并发
    写入这些注册表。
    """
    root = Path(case_dir)
    db_path = Path(registry) if registry is not None else root / "run_log" / "registry.db"
    with open_readonly(db_path) as db:
        rows = read_rows(db)
        owned = declared_identities(db)
    foreign = set().union(
        *(taken for table, taken in owned.items() if table != "backtest_runs"), set()
    )

    unexplained = tuple(
        sorted(
            row.address
            for row in rows
            if row.moved and pre_elision_hash(row.prediction_hash, row.spec) != row.address
        )
    )

    by_target: dict[str, list[Row]] = {}
    for row in rows:
        by_target.setdefault(row.computed, []).append(row)

    mapping: dict[str, str] = {}
    merges: list[Merge] = []
    for target, members in sorted(by_target.items()):
        if len(members) == 1:
            row = members[0]
            if row.moved:
                mapping[row.address] = target
            continue
        ordered = sorted(members, key=lambda member: (member.created_at, member.address))
        survivor, retired = ordered[0], ordered[1:]
        proved, reason = prove_merge(ordered, artifact_root=root / "run_log" / "backtest")
        merges.append(
            Merge(
                target=target,
                survivor=survivor.address,
                retired=tuple(member.address for member in retired),
                proved=proved,
                reason=reason,
            )
        )
        if proved and survivor.address != target:
            mapping[survivor.address] = target

    return RekeyPlan(
        case_study=root.name,
        rows=len(rows),
        reachable=sum(1 for row in rows if not row.moved),
        mapping=mapping,
        merges=tuple(merges),
        unexplained=unexplained,
        namespace_clashes=tuple(sorted(_touched_addresses(mapping, merges) & foreign)),
    )
