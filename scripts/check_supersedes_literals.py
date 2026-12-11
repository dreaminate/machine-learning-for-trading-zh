#!/usr/bin/env python3
"""Every committed supersedes literal still names a live generation.

A notebook that has published an official population and then moved a training identity has
to name the snapshot it replaces, or ``OfficialPopulation.create`` refuses the write. That
hash is committed source, so it goes stale whenever the registry tip moves without the
literal moving with it - a reset, a refit, a chain someone else advanced.

**Nothing that runs before a production chain can catch that.** A preview never resolves a
supersedes hash at all: ``supersedes_for_run`` returns ``None`` for any tier but
``canonical``, and that guard is correct - a preview is discarded with its workspace, has no
lineage to extend, and ``run_model_population`` refuses one that carries a hash. So a smoke
pass says nothing about the literals, and on 2026-09-06 twelve ``sp500_options`` notebooks
passed smoke and three failed the real chain fifteen minutes later on eleven stale literals.

CI cannot catch it either, and that is why this is a script rather than only a test:
``run_log/`` is gitignored and no registry is tracked, so a checkout has nothing to check
against. This runs where the registries live, before a chain is queued.

**It is keyed on the hash, not on the population name, and that is not incidental.** Only
some notebooks build their name as ``POPULATION_NAME or "a-literal"``; the rest use an
f-string over the label set or a module constant. A name-keyed scan cannot read those
statically - it skips them and reports green, which on the corpus this was written against
meant missing 8 of 17 literals including 3 of the 6 stale ones. Looking the declared hash up
in ``official_populations`` and resolving the lineage of whatever name owns it reads all of
them. Do not simplify this back to a name lookup.

**Two lineages, and every declaration name.** A hash is looked up in ``official_populations``
and in ``candidate_set_names``, which have the same shape and the same resolver rule -
``candidate_set_supersedes`` offers a declared hash when it is the head or what the head
replaced, exactly as ``population_supersedes`` does. And every ``SUPERSEDES_*`` constant is
read, not a list of two: the corpus holds 24 distinct names, and the candidate-set ones hold a
``dict`` keyed by set name rather than a string.

**The declaration that is ABSENT is the one that costs a fit**, and no literal check can see
it. ``us_equities_panel/06_linear`` ran with ``SUPERSEDES_SETS = {}`` - nothing to classify, so
every literal passed - and was refused at registration after 78 minutes of cold fit and 19.2 h
of registered fit over 64 configs: ``a changed candidate set named
'us-equities-fwd-ret-1d-linear-v1' must explicitly supersedes 454f73021f33``. So the check runs
per LIVE GENERATION as well as per literal: a candidate set with a head that no declaration in
the case study names, by name or by hash, is reported with the hash to paste.

The condition there is a head existing at check time, never a name appearing in source.
Declaring nothing is correct until a generation exists to supersede - ``create`` refuses a
first version that claims to replace one - so a rule keyed on the source would have failed
``06_linear`` on the run where it was right. Reported by default and fatal only under
``--require-declarations``, because the declaration is resolved in the worktree at launch
rather than committed ahead of the run: a notebook on ``main`` is expected to name only what
it has already replaced.

Usage::

    python scripts/check_supersedes_literals.py                    # every case study
    python scripts/check_supersedes_literals.py --case-study etfs  # one
    python scripts/check_supersedes_literals.py --json             # machine-readable
    python scripts/check_supersedes_literals.py --case-study etfs --require-declarations

**A literal one generation behind is a refusal, not a pass.** The resolvers offer a declared
hash when it is the tip OR when it is what the tip replaced, and the second arm made this script
report "live: names what the tip of X replaced; a re-run resolves to it". That reading is true of
an unchanged re-run and false of every other run: ``create`` accepts the tip and nothing else,
so the run whose membership MOVES is refused at the freeze. On 2026-09-11 that was 19 of the 25
literals this script called live, including the two in ``us_equities_panel/06_linear`` that had
just cost 78 minutes of cold fitting - reproduced end to end against ``OfficialPopulation.create``
and ``CandidateSet.create`` in ``tests/test_supersedes_declares_intent.py``. They are reported
``behind`` and refuse exactly as ``stale`` does.

**The repair this prints is ``"live"``, never the current hash.** Pasting the tip is correct
until the next publish of whatever freezes that lineage, which is the loop these literals have
been in since #944. ``SUPERSEDES_LIVE`` names the lineage rather than quoting a generation of it
and is resolved against the registry at run time, so a declaration that carries it is reported
``intent`` and has nothing left to go stale - and it is right on a reader's clean clone, where
there is no generation and the resolvers withhold it.

**What a stale literal does and does not cost, because the difference decides what this
refuses.** ``OfficialPopulation.create`` reads the declared predecessor only when the member
list has moved: an unchanged re-run matches on members and returns the published population
without ever looking at it. So a stale literal is a latent fault, not a certain failure - it
fires on the run whose membership changes, which is the refit a chain is queued for, and
which is exactly the run that has already paid for its fit by the time it is refused. That
is why this refuses rather than warns, and why the refusal is waivable by name.

Exit status is 1 when a literal is refused at the freeze - dead, or one generation behind -
AND the registry can name the head it should have named. `unresolved` - the hash is in no lineage and the notebook's population name cannot be
read without executing it - is reported and never blocks: refusing there would be the check
asserting knowledge it does not have. A case study with no registry on disk is reported and
does not fail either; that is a reader's clone. ``--allow-stale-supersedes`` waives the
refusal for a run whose membership is known to be unchanged.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from case_studies.research.population import SUPERSEDES_LIVE  # noqa: E402
from case_studies.utils.registry.store import current_causal_identities  # noqa: E402
from scripts.registry_store_root import registry_store_root  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# 使用 AST 读取，而非模式匹配。正则表达式必须猜测类型注解和引号形式，而已提交语料中两者都不一致：
# `cme_futures/09_dl_lstm.py` 注解为 `str | None`，`fx_pairs/11_causal_dml.py` 则将 JSON
# 放在跨两行的括号内。若模式漏掉任一形式，就会将声明视为不存在，什么也不报告；
# 本脚本要防止的失败便会出现在脚本自身内部。
_POPULATION_NAME = "SUPERSEDES_POPULATION"
_CAUSAL_NAME = "SUPERSEDES_CAUSAL"
_SUPERSEDES_PREFIX = "SUPERSEDES"

# 读取每个 `SUPERSEDES_*` 常量，而非最初在此列出的两个。已提交语料使用了 24 个不同名称：
# `SUPERSEDES_SETS`、`SUPERSEDES_CANDIDATE_SETS`、`SUPERSEDES_MODEL_POPULATION`、
# `SUPERSEDES_COST_BACKTESTS` 及另外 20 个。仅仅读取其中两个，曾使 `us_equities_panel`
# 在 2026-09-11 报告 "0 declared literal(s); 0 stale"，而 `06_linear.py:124` 实际声明了
# 两个当前有效的值。以名称前缀而非清单为依据，才能让第 25 个名称在写入当天就被看到。
#
# 对单条沿革，值为字符串；若一个 Notebook 冻结多条沿革，则为 `dict[name, hash]`。
# 字典不是 `ast.Constant`，因此旧读取器跳过了语料中每个字典值声明，无论其名称是什么。


def _declared_literals(source: str) -> dict[str, str | dict[str, str]]:
    """获取赋给每个 ``SUPERSEDES*`` 名称的值，不论赋值采用何种形式。"""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    found: dict[str, str | dict[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign):
            targets = [node.target]
        elif isinstance(node, ast.Assign):
            targets = node.targets
        else:
            continue
        for target in targets:
            if not isinstance(target, ast.Name) or not target.id.startswith(_SUPERSEDES_PREFIX):
                continue
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                # 在运行时构建，此处无法读取；调用者应如实报告，而非猜测。
                # 这与 `_population_name` 给出的答复相同。
                continue
            if isinstance(value, str) or (
                isinstance(value, dict)
                and all(isinstance(k, str) and isinstance(v, str) for k, v in value.items())
            ):
                found[target.id] = value
    return found


def _declared_pairs(value: str | dict[str, str]) -> list[tuple[str | None, str]]:
    """为声明返回 ``(lineage name, hash)``；字典声明会自行指定名称。"""
    if isinstance(value, dict):
        return [(name, h) for name, h in value.items() if h]
    return [(None, value)] if value else []


# 本脚本可能给出的所有判定。只定义一次，因为语料扫描的允许列表曾是另一份副本，且发生了漂移：
# #944 添加了 `undeclared`，却从未进入测试；测试会跳过没有 registry 的情况，
# 因此这种漂移在 CI 中必然不可见，而扫描在唯一运行它的机器上仍断言两个发布版本之前的状态集合。
STATUSES = (
    "live",  # 声明指向最新代次；重新拟合会在其上发布
    "intent",  # SUPERSEDES_LIVE：指定沿革名称，再查找代次
    "behind",  # 指向已被最新代次替代的代次；成员变化时被拒绝
    "stale",  # 沿革已有代次，却未指向其中任何一个；被拒绝
    "superseded",  # 仅用于因果：不再是当前身份，但未改动的重运行允许如此
    "undeclared",  # 案例研究中没有任何声明指向的当前有效代次
    "unresolved",  # 不属于任何沿革，此处无法判断它已失效还是首个代次
    "forked",  # 两个代次都未被替代；没有可以辩护的唯一答案
    "no-registry",  # 读者克隆的仓库
)


@dataclass
class Finding:
    case_study: str
    notebook: str
    declared: str
    status: str
    detail: str
    parameter: str = _POPULATION_NAME
    # 若能确定，给出应粘贴的值：当前头部，或在确实为首个代次时给出 ""。
    # None 表示无法确定，作者必须自行查看。
    remedy: str | None = None
    # 按标签的因果声明为它指定的标签。修复必须替换映射中的对应条目，而非整个声明：
    # 对拟合多个标签的 Notebook，`supersedes_for` 会拒绝单独一个哈希。
    label: str | None = None

    @property
    def refused_at_the_freeze(self) -> bool:
        """在改变成员的运行中，``create`` 是否会拒绝此声明。

        有两种状态会被拒绝；只读取 ``stale``，曾使语料中 25 个 ``live`` 判定中的 19 个
        被误报为通过，尽管它们全都会被拒绝。常见的是 ``behind``：
        字面量指定被最新代次替代的代次，解析器会提供它，随后 ``create`` 却会拒绝，
        因为它只接受最新代次。
        """
        return self.status in ("stale", "behind")


def _intent_finding(case_study: str, notebook: str, parameter: str, name: str | None) -> Finding:
    """通过名称指定当前有效代次，而非直接引用哈希的声明。

    无需分类，也不存在会失效的值。仍报告它而非丢弃，是因为若某个名称完全不出现在输出中，
    看起来就像无人声明过它，而本脚本正是为了让这种缺失显现出来。
    """
    return Finding(
        case_study,
        notebook,
        SUPERSEDES_LIVE,
        "intent",
        f"names the live generation of {name!r} rather than a hash; nothing here goes stale"
        if name
        else "names the live generation of whatever lineage this notebook publishes under, "
        "rather than a hash; nothing here goes stale",
        parameter,
        label=name,
    )


_POPULATION_NAME_ASSIGN = re.compile(
    r'^population_name\s*=\s*POPULATION_NAME\s*or\s*"([^"]+)"', re.M
)


def _population_name(source: str) -> str | None:
    """Notebook 以字面量指定的默认总体名称。

    有意只解析部分情况。多数 Notebook 使用 `POPULATION_NAME or "a-literal"`，
    但有些会根据标签集或模块常量用 f-string 构造名称，无法在不执行 Notebook 的情况下读取。
    调用者必须将 `None` 视为“未知”，绝不能视为“不存在代次”；
    按后一种方式理解，会使按名称扫描时静默跳过三分之一的语料。
    """
    match = _POPULATION_NAME_ASSIGN.search(source)
    return match.group(1) if match else None


def _registry_for(case_study: str, artifacts_root: Path) -> Path:
    return artifacts_root / case_study / "run_log" / "registry.db"


# 声明哈希可能所在的两张沿革表。它们的结构相同：名称、哈希及其替代的哈希。
# `candidate_set_supersedes` 对候选集所作的判断，与 `population_supersedes` 对总体相同：
# 若声明哈希是头部或被头部替代的代次，就提供它，否则扣下它
# （`case_studies/research/comparison.py:112-123`）。因此两者共用一个分类器，
# 唯一的区别是读取哪张表。
_LINEAGES: tuple[tuple[str, str], ...] = (
    ("official_populations", "population_hash"),
    ("candidate_set_names", "set_hash"),
)


def _current_generation(
    db: sqlite3.Connection,
    name: str,
    *,
    table: str = "official_populations",
    hash_column: str = "population_hash",
) -> tuple[str, str | None] | None:
    """*name* 下当前生效的快照：没有任何其他快照替代它。

    规则与 ``OfficialPopulation.one`` 和 ``CandidateSet.one`` 相同。
    若出现分叉，即两个都未被替代的快照，就没有可以辩护的唯一答案；应报告，而非任选其一。
    """
    rows = db.execute(
        f"SELECT {hash_column}, supersedes_hash FROM {table} WHERE name = ?",  # noqa: S608
        (name,),
    ).fetchall()
    if not rows:
        return None
    superseded = {row[1] for row in rows if row[1] is not None}
    heads = [row for row in rows if row[0] not in superseded]
    if len(heads) != 1:
        raise ValueError(f"{len(heads)} current snapshots among {len(rows)} under {name!r}")
    return heads[0]


def _owning_lineage(db: sqlite3.Connection, declared: str) -> tuple[str, str, str] | None:
    """为包含 *declared* 的沿革返回 ``(table, hash column, name)``。

    以哈希而非名称为键，这是整个脚本的基础规则：声明的变量名不能说明它属于哪条沿革。
    在已提交的语料中，同一个文件会在两个不同的 ``SUPERSEDES_*`` 名称下，
    分别声明总体哈希和候选集哈希。
    """
    for table, hash_column in _LINEAGES:
        try:
            row = db.execute(
                f"SELECT name FROM {table} WHERE {hash_column} = ?",  # noqa: S608
                (declared,),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc):
                raise
            continue
        if row is not None:
            return table, hash_column, row[0]
    return None


def _declared_causal_hashes(literal: str) -> list[tuple[str, str | None]]:
    """为 ``SUPERSEDES_CAUSAL`` 声明中的每个哈希返回 ``(hash, label)``。

    按标签声明时会指明标签，因此可以为失效声明给出应粘贴的身份。
    单独一个哈希不会指明标签，此时只能从运行中获知标签。
    """
    text = literal.strip()
    if not text:
        return []
    if text.startswith("{"):
        try:
            mapping = json.loads(text)
        except json.JSONDecodeError:
            # `supersedes_for` 会在拟合前为此抛出错误；此处无须解析。
            return []
        return [(str(v), str(k)) for k, v in mapping.items() if v]
    return [(text, None)]


def _causal_remedy(db: sqlite3.Connection, label: str | None) -> str | None:
    """标签已知时，失效因果声明应当指向的身份。

    恰好只有一个当前身份时，才有值得打印的答案。没有或多于一个都不满足条件；
    在多个身份之间猜测，会让作者粘贴错误的哈希。
    """
    if not label:
        return None
    try:
        current = list(current_causal_identities(db, label=label))
    except sqlite3.OperationalError:
        return None
    return current[0] if len(current) == 1 else None


def _check_causal(case_study: str, notebook: Path, registry: Path, literal: str) -> list[Finding]:
    """对 ``SUPERSEDES_CAUSAL`` 声明指定的每个哈希进行分类。

    这里只有一种判定属于失败，边界比初看时更窄。当哈希是标签的当前身份时，
    ``causal_supersedes`` 会提供它，否则扣下它；而扣下并不自动意味着有错。
    一个已经发布后继结果且未再改动的 Notebook 仍会声明前驱：哈希被扣下，
    运行器解析到已缓存的后继结果，没有任何失败。让作者“修复”这个字面量，
    会让他们声明一个已经将原身份记录为前驱的哈希。

    在这些解读下都不可能正确的，是 registry 从未保存过的哈希。
    没有可解析到的目标，也没有缓存，因此在 DML 拟合和每次安慰剂重新拟合后，写入会被拒绝。
    这是本脚本唯一会判为失败的因果状态。

    是否属于当前身份，由解析器本身 ``current_causal_identities`` 决定，
    而非在此扫描 supersedes 列：解析器还会排除身份版本过时的记录和非规范层级的记录。
    若重新实现时忽略任何一项，就会放行规范 Notebook 随后会扣下的哈希。
    """
    findings: list[Finding] = []
    for declared, declared_label in _declared_causal_hashes(literal):
        if not registry.exists():
            findings.append(
                Finding(
                    case_study,
                    notebook.name,
                    declared,
                    "no-registry",
                    "no registry on disk; a clone withholds this and publishes on its own",
                    _CAUSAL_NAME,
                )
            )
            continue
        db = sqlite3.connect(f"file:{registry}?mode=ro", uri=True)
        try:
            rows = db.execute(
                "SELECT label FROM causal_runs WHERE causal_hash = ?", (declared,)
            ).fetchall()
            if not rows:
                # 与总体路径相同，缺失本身并非证据：空的或刚重置的 `causal_runs` 会扣下哈希，
                # 而注册会接受首个身份，因此在此拒绝会阻塞合法的首次运行。
                # 只有当本声明指定的标签已存在当前身份时，它才有错；而单独的声明并不指定标签。
                current_for_label = (
                    set(current_causal_identities(db, label=declared_label))
                    if declared_label
                    else set()
                )
                if current_for_label:
                    findings.append(
                        Finding(
                            case_study,
                            notebook.name,
                            declared,
                            "stale",
                            f"no causal run with this hash exists, and {declared_label!r} "
                            f"already resolves to {sorted(current_for_label)[0]}; the write "
                            "is refused after the fit and every placebo refit",
                            _CAUSAL_NAME,
                            _causal_remedy(db, declared_label),
                            declared_label,
                        )
                    )
                else:
                    findings.append(
                        Finding(
                            case_study,
                            notebook.name,
                            declared,
                            "unresolved",
                            "no causal run with this hash exists, and no current identity was "
                            "found for the label it is declared under - so it is either dead "
                            "or waiting for a first publication, and which cannot be told "
                            "from here",
                            _CAUSAL_NAME,
                            None,
                            declared_label,
                        )
                    )
                continue
            label = rows[0][0]
            current = set(current_causal_identities(db, label=label))
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc):
                raise
            findings.append(
                Finding(case_study, notebook.name, declared, "no-registry", str(exc), _CAUSAL_NAME)
            )
            continue
        finally:
            db.close()

        if declared in current:
            status, detail = "live", f"a current causal identity for {label!r}"
        else:
            # 报告但不判失败。参见文档字符串：成功替代后未作改动的重运行，
            # 正会呈现这种状态，而且是正确的。
            status, detail = (
                "superseded",
                f"no longer current for {label!r}; correct for an unchanged re-run, which "
                "resolves to the cached successor, and wrong only if this run publishes a "
                "new identity",
            )
        findings.append(Finding(case_study, notebook.name, declared, status, detail, _CAUSAL_NAME))
    return findings


def _check_lineage_literal(
    case_study: str,
    notebook: Path,
    registry: Path,
    parameter: str,
    pairs: list[tuple[str | None, str]],
) -> list[Finding]:
    """依据包含声明哈希的沿革表，对该哈希进行分类。

    这里将总体分类器应用于其他每个 ``SUPERSEDES_*`` 名称。由于解析器相同，
    判定也仍有三种：指向头部的哈希会在其上发布；指向被头部替代的代次的哈希会解析到头部；
    其他哈希则会被扣下，并在付出拟合成本后由 ``create`` 拒绝。

    值为字典的声明会自行指定沿革名称，这严格多于总体路径所能读取的信息：
    即使哈希不属于任何沿革，名称仍能说明是否存在可被替代的代次，
    因此可以为失效哈希给出应粘贴的头部，而不是报告为无法解析。
    """
    findings: list[Finding] = []
    if not registry.exists():
        return [
            Finding(
                case_study,
                notebook.name,
                declared,
                "no-registry",
                "no registry on disk; a clone publishes generation one and withholds this",
                parameter,
                label=name,
            )
            for name, declared in pairs
        ]

    db = sqlite3.connect(f"file:{registry}?mode=ro", uri=True)
    try:
        for name, declared in pairs:
            if declared == SUPERSEDES_LIVE:
                findings.append(_intent_finding(case_study, notebook.name, parameter, name))
                continue
            owner = _owning_lineage(db, declared)
            if owner is None:
                # 缺失本身并非证据：重置后的 registry 或读者的空 registry 会扣下哈希，
                # 而 `create` 会发布首个代次。只有本声明指定的名称下已存在代次时，它才有错。
                head = None
                if name:
                    for table, hash_column in _LINEAGES:
                        try:
                            head = _current_generation(
                                db, name, table=table, hash_column=hash_column
                            )
                        except sqlite3.OperationalError:
                            continue
                        except ValueError as exc:
                            findings.append(
                                Finding(
                                    case_study,
                                    notebook.name,
                                    declared,
                                    "forked",
                                    str(exc),
                                    parameter,
                                    label=name,
                                )
                            )
                            head = None
                            break
                        if head is not None:
                            break
                if head is not None:
                    tip, tip_supersedes = head
                    findings.append(
                        Finding(
                            case_study,
                            notebook.name,
                            declared,
                            "stale",
                            f"{name!r} is at {tip} (superseding {tip_supersedes}) and this "
                            "hash is in no lineage the registry holds",
                            parameter,
                            SUPERSEDES_LIVE,
                            name,
                        )
                    )
                else:
                    findings.append(
                        Finding(
                            case_study,
                            notebook.name,
                            declared,
                            "unresolved",
                            "this hash is in no lineage the registry holds, and no generation "
                            f"was found under {name!r}"
                            if name
                            else "this hash is in no lineage the registry holds, and the "
                            "declaration states no name to look one up under",
                            parameter,
                            label=name,
                        )
                    )
                continue

            table, hash_column, owner_name = owner
            try:
                head = _current_generation(db, owner_name, table=table, hash_column=hash_column)
            except ValueError as exc:
                findings.append(
                    Finding(
                        case_study,
                        notebook.name,
                        declared,
                        "forked",
                        str(exc),
                        parameter,
                        label=name,
                    )
                )
                continue
            assert head is not None  # 刚找到的哈希至少有其自身所在的一行
            tip, tip_supersedes = head
            remedy = None
            if declared == tip:
                status, detail = (
                    "live",
                    f"names the tip of {owner_name!r}; a refit publishes over it",
                )
            elif declared == tip_supersedes:
                status, detail = (
                    "behind",
                    f"{owner_name!r} is at {tip} and this names the generation {tip} replaced. "
                    "An unchanged re-run resolves to the tip and is fine; the run that MOVES "
                    "its members is refused at the freeze, because create accepts the tip and "
                    "nothing else",
                )
                remedy = SUPERSEDES_LIVE
            else:
                status, detail = (
                    "stale",
                    f"{owner_name!r} is at {tip} (superseding {tip_supersedes}); this literal "
                    "is neither",
                )
                remedy = SUPERSEDES_LIVE
            findings.append(
                Finding(
                    case_study, notebook.name, declared, status, detail, parameter, remedy, name
                )
            )
    finally:
        db.close()
    return findings


# 冻结候选集的 Notebook。只有这种 Notebook 需要声明：
# 通过 `CandidateSet.one` 读取候选集的 Notebook 会获得当前生效的代次，不会替代任何内容。
_FREEZES = re.compile(r"candidate_set_supersedes|CandidateSet\.create|\.freeze\(")

# 将可能指定沿革名称的 f-string 转为 SQL LIKE 模式。`f"us-equities-{label}-linear-v1"`
# 会变为 `us-equities-%-linear-v1`，使静态读取器无需执行 Notebook 就能枚举其将冻结的集合。
# 字典键无法做到这一点，因为缺失的声明恰好就是字典中没有的条目。
_MIN_TEMPLATE_LITERAL = 8


def _freeze_templates(source: str) -> set[str]:
    """在可以读取的情况下，为 *source* 构造的沿革名称生成 LIKE 模式。

    丢弃退化模板，而非猜测。`f"{a}-{b}"` 会变成 `%-%`，匹配表中的每个名称，
    从而把整个 registry 都归到一个 Notebook 下；因此，模式必须含有真正的字面文本，
    且不能以通配符开头。
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    patterns: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.JoinedStr):
            continue
        pattern = ""
        literal_chars = 0
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                pattern += part.value.replace("%", r"\%").replace("_", r"\_")
                literal_chars += len(part.value)
            else:
                pattern += "%"
        if (
            literal_chars >= _MIN_TEMPLATE_LITERAL
            and "%" in pattern
            and not pattern.startswith("%")
        ):
            patterns.add(pattern)
    return patterns


def _undeclared_heads(case_study: str, registry: Path, notebooks: list[Path]) -> list[Finding]:
    """本案例研究中没有任何声明覆盖的当前有效候选集代次。

    这是会浪费一次拟合的另一半问题，并非检查失效字面量。2026-09-10，
    `us_equities_panel` 声明了 `SUPERSEDES_SETS = {}`，没有可分类内容，因此所有字面量检查都通过；
    随后 `06_linear` 冷启动拟合运行了 78 分钟，64 个配置登记的拟合时长合计 19.2 小时，
    却在注册时被拒绝，提示 `a changed candidate set named
    'us-equities-fwd-ret-1d-linear-v1' must explicitly supersedes 454f73021f33`。

    条件是现在存在当前头部，而非名称出现在源代码中。不能报告首个代次：
    在那次运行之前，`fwd_ret_5d` 和 `fwd_ret_21d` 都没有代次，不为它们声明任何内容是正确的，
    而且 ``create`` 会拒绝声称要替代已有代次的首个版本。它们现在已有头部，
    因此下次改变成员的运行会被拒绝，除非作出声明。

    覆盖关系按名称或哈希判断，因为字符串值的声明不会指定集合名称，只能通过哈希定位；
    这也是本脚本其他地方都以哈希为键的原因。

    **标量 ``SUPERSEDES_LIVE`` 无法由两者中的任何一个定位。**它既没有指定名称，也不是哈希，
    因此通过它声明的集合在这里会被视为未声明：``sp500_options/13_portfolio_management``
    就使用三个标量参数，而非一个映射。Notebook 的哪个标量覆盖哪个被冻结的集合，
    由调用处传给它的 ``name=`` 决定，静态读取无法恢复这一关系。
    所以仍会报告这种头部，因为凭空假定覆盖关系会放过代价高昂的情况；
    但报告会说明找到了哨兵值，而不会声称没有任何声明。
    映射条目无需这些处理：键本身就是名称，因此 ``{"the-set": "live"}`` 可按名称判定覆盖。
    """
    if not registry.exists():
        return []
    db = sqlite3.connect(f"file:{registry}?mode=ro", uri=True)
    try:
        try:
            rows = db.execute(
                "SELECT name, set_hash, supersedes_hash FROM candidate_set_names"
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc):
                raise
            return []

        by_name: dict[str, list[tuple[str, str | None]]] = {}
        for name, set_hash, supersedes in rows:
            by_name.setdefault(name, []).append((set_hash, supersedes))
        heads: dict[str, tuple[str, str | None]] = {}
        for name, generations in by_name.items():
            superseded = {s for _, s in generations if s}
            live = [g for g in generations if g[0] not in superseded]
            if len(live) == 1:
                heads[name] = live[0]

        declared_names: set[str] = set()
        declared_hashes: set[str] = set()
        owners: dict[str, list[str]] = {}
        # 带有标量哨兵值的 Notebook；它声明意图，但不指定名称。
        sentinel_scalars: dict[str, list[str]] = {}
        for notebook in notebooks:
            source = notebook.read_text(encoding="utf-8", errors="ignore")
            for parameter, value in _declared_literals(source).items():
                if value == SUPERSEDES_LIVE:
                    sentinel_scalars.setdefault(notebook.name, []).append(parameter)
                for lineage_name, declared in _declared_pairs(value):
                    if lineage_name:
                        declared_names.add(lineage_name)
                    declared_hashes.add(declared)
            if not _FREEZES.search(source):
                continue
            for pattern in _freeze_templates(source):
                for name in heads:
                    if db.execute("SELECT ? LIKE ? ESCAPE '\\'", (name, pattern)).fetchone()[0]:
                        owners.setdefault(name, []).append(notebook.name)

        findings: list[Finding] = []
        for name, (tip, tip_supersedes) in sorted(heads.items()):
            if name in declared_names or tip in declared_hashes:
                continue
            if tip_supersedes and tip_supersedes in declared_hashes:
                continue
            attributed = sorted(set(owners.get(name, [])))
            # 归属只是注释，绝不是键。即使没有 Notebook 指定某个名称的模板——`cme_futures`
            # 的全部十一个名称都用普通字面量构建——它仍可能是未被声明的当前头部。
            # 在案例研究下报告它，比因无法确定归属而将它丢弃更有用。
            if len(attributed) == 1:
                notebook_name, where = attributed[0], f"{attributed[0]} freezes it"
            else:
                notebook_name = _UNATTRIBUTED
                where = (
                    f"frozen by one of {attributed}"
                    if attributed
                    else "no notebook states this name as a readable template"
                )
            scalars = sorted({p for nb in attributed for p in sentinel_scalars.get(nb, [])})
            if scalars:
                # 存在哨兵值，但无法定位其覆盖对象。应如实说明，不能错误地声称“没有声明指定它”，
                # 也不能将其视为已覆盖，否则就会放过本检查要捕捉的情况。
                detail = (
                    f"{name!r} is live at {tip} and no declaration in this case study names it "
                    f"or its hash; {where}, and that notebook declares {', '.join(scalars)} = "
                    f'"{SUPERSEDES_LIVE}" - a scalar sentinel states no name, so which set it '
                    "covers is decided at the call site and cannot be read here. Confirm it is "
                    "passed with this set's name; the next run that moves the members of an "
                    "undeclared set is refused at the freeze, after the fit"
                )
            else:
                detail = (
                    f"{name!r} is live at {tip} and no SUPERSEDES_* declaration in this case "
                    f"study names it or its hash; {where}. The next run that moves its "
                    "members is refused at the freeze, after the fit"
                )
            findings.append(
                Finding(
                    case_study,
                    notebook_name,
                    tip,
                    "undeclared",
                    detail,
                    "SUPERSEDES_SETS",
                    SUPERSEDES_LIVE,
                    name,
                )
            )
        return findings
    finally:
        db.close()


def check_case_study(case_study: str, *, repo_root: Path, artifacts_root: Path) -> list[Finding]:
    findings: list[Finding] = []
    registry = _registry_for(case_study, artifacts_root)
    notebooks = sorted((repo_root / "case_studies" / case_study).glob("[0-9]*.py"))
    findings.extend(_undeclared_heads(case_study, registry, notebooks))

    for notebook in notebooks:
        declared_by_name = _declared_literals(notebook.read_text(encoding="utf-8", errors="ignore"))
        causal = declared_by_name.get(_CAUSAL_NAME, "")
        if causal and isinstance(causal, str):
            findings.extend(_check_causal(case_study, notebook, registry, causal))

        # 其他每个 `SUPERSEDES_*` 名称都经过共用的沿革分类器。
        # 总体声明保留下方的独立分支，因为哈希缺失时，它可以回退到 `_population_name`，
        # 从源代码中读取名称。
        for parameter, value in sorted(declared_by_name.items()):
            if parameter in (_CAUSAL_NAME, _POPULATION_NAME):
                continue
            pairs = _declared_pairs(value)
            if pairs:
                findings.extend(
                    _check_lineage_literal(case_study, notebook, registry, parameter, pairs)
                )

        declared = declared_by_name.get(_POPULATION_NAME, "")
        if not declared or not isinstance(declared, str):
            continue

        if declared == SUPERSEDES_LIVE:
            # 这是本脚本唯一不必读取名称的声明。其他每种总体判定都需要 `_population_name`，
            # 而它有意只解析部分情况：用 f-string 或模块常量构建的名称，无法在不执行 Notebook 的情况下读取，
            # 因此语料中有五个字面量无法解析。哨兵值在运行时按调用处已有的名称解析，
            # 所以此处无须查找，也不存在会漂移的值。
            findings.append(_intent_finding(case_study, notebook.name, _POPULATION_NAME, None))
            continue

        if not registry.exists():
            findings.append(
                Finding(
                    case_study,
                    notebook.name,
                    declared,
                    "no-registry",
                    "no registry on disk; a clone publishes generation one and withholds this",
                )
            )
            continue

        db = sqlite3.connect(f"file:{registry}?mode=ro", uri=True)
        try:
            row = db.execute(
                "SELECT name FROM official_populations WHERE population_hash = ?", (declared,)
            ).fetchone()
            if row is None:
                # 哈希缺失本身并非证据。`population_supersedes` 会扣下无法定位的哈希，
                # 随后 `create` 发布首个代次；对重置后或新初始化的 registry，这完全正确，
                # 因此在此判失败会阻塞本能成功的运行。只有在本 Notebook 发布所用的名称下已存在代次时，
                # 声明才有错，这需要获知名称；若名称是 f-string 或模块常量，就无法读取，
                # 如实的答复应是此声明无法解析。
                statically_named = _population_name(
                    notebook.read_text(encoding="utf-8", errors="ignore")
                )
                head = None
                if statically_named:
                    try:
                        head = _current_generation(db, statically_named)
                    except ValueError as exc:
                        findings.append(
                            Finding(case_study, notebook.name, declared, "forked", str(exc))
                        )
                        continue
                if head is not None:
                    tip, tip_supersedes = head
                    findings.append(
                        Finding(
                            case_study,
                            notebook.name,
                            declared,
                            "stale",
                            f"{statically_named!r} is at {tip} (superseding {tip_supersedes}) "
                            "and this hash is in no lineage the registry holds",
                            _POPULATION_NAME,
                            SUPERSEDES_LIVE,
                        )
                    )
                else:
                    findings.append(
                        Finding(
                            case_study,
                            notebook.name,
                            declared,
                            "unresolved",
                            "this hash is in no lineage the registry holds, and no generation "
                            "was found under the name this notebook publishes under - so it "
                            "is either dead or waiting for a first publication, and which one "
                            "cannot be told from here",
                        )
                    )
                continue
            name = row[0]
            try:
                head = _current_generation(db, name)
            except ValueError as exc:
                findings.append(
                    Finding(
                        case_study, notebook.name, declared, "forked", str(exc), _POPULATION_NAME
                    )
                )
                continue
        except sqlite3.OperationalError as exc:
            # 早于该表的 registry 仍属于读者克隆仓库的情况，并非失效字面量。
            # 其他情况——锁超时、I/O 错误——都不能作为证据。
            if "no such table" not in str(exc):
                raise
            findings.append(Finding(case_study, notebook.name, declared, "no-registry", f"{exc}"))
            continue
        finally:
            db.close()

        assert head is not None  # 刚找到的哈希至少有其自身所在的一行
        tip, tip_supersedes = head
        remedy = None
        if declared == tip:
            status, detail = "live", f"names the tip of {name!r}; a refit publishes over it"
        elif declared == tip_supersedes:
            status, detail = (
                "behind",
                f"{name!r} is at {tip} and this names the generation {tip} replaced. An "
                "unchanged re-run resolves to the tip and is fine; the run that MOVES its "
                "members is refused at the freeze, because create accepts the tip and nothing "
                "else",
            )
            remedy = SUPERSEDES_LIVE
        else:
            status, detail = (
                "stale",
                f"{name!r} is at {tip} (superseding {tip_supersedes}); this literal is neither",
            )
            remedy = SUPERSEDES_LIVE
        findings.append(
            Finding(case_study, notebook.name, declared, status, detail, _POPULATION_NAME, remedy)
        )

    return findings


def check_all(*, repo_root: Path, artifacts_root: Path, only: str | None = None) -> list[Finding]:
    case_studies = (
        [only]
        if only
        else sorted(p.name for p in (repo_root / "case_studies").iterdir() if p.is_dir())
    )
    findings: list[Finding] = []
    for case_study in case_studies:
        if not (repo_root / "case_studies" / case_study).is_dir():
            continue
        findings.extend(
            check_case_study(case_study, repo_root=repo_root, artifacts_root=artifacts_root)
        )
    return findings


def default_artifacts_root() -> Path:
    """从已解析的 ``run_log`` 推导 registry 实际所在的目录树。

    绝不使用固定绝对路径，也不使用未经解析的检出目录。直到 2026-10-19，
    此处仍硬编码为 ``~/ml4t/artifacts/case_studies``，而该目录已在 2026-09-24 的存储整合中删除。
    因此本脚本每次运行都会对全部九个案例研究报告 ``no registry on disk``，
    最后以它原本要给出的那一行结论收尾：``0 live generation(s) declared nowhere``。
    其代价以及为何要推导而非指定根目录，见 :mod:`scripts.registry_store_root`。
    """
    return registry_store_root(REPO_ROOT)


def undeclared_fix(finding: Finding) -> str:
    """How to declare an undeclared generation, for a notebook that has already run.

    The launch-time form, not the source edit. Editing the notebook's SUPERSEDES_* mapping
    declares the same thing, but every freezing notebook that has run is stamped, so the
    edit returns STALE and owes a full re-render - costed at 44.15 h across the five
    `us_equities_panel` notebooks that freeze the twelve live generations.

    `:json=` and not `-p`. Papermill's `-p` is scalar-only: `_resolve_type` returns
    True/False/None/int/float and otherwise the bare string, so `-p SUPERSEDES_SETS
    '{"x": "live"}'` injects a str and `SUPERSEDES_SETS.get(...)` raises AttributeError at
    the freeze, after the fit - strictly worse than the re-render it was meant to avoid.
    `nb-run.sh`'s `KEY:json=VALUE` passes a one-key YAML document (`papermill -y`), which
    arrives as a mapping. The parameter is on `notebook_provenance.PRODUCTION_SAFE_PARAMETERS`,
    so a run carrying it still publishes rather than going to a scratch copy.
    """
    declaration = json.dumps({finding.label: finding.remedy})
    return (
        f"fix: pass {finding.parameter}:json='{declaration}' to nb-run.sh when you launch "
        f"{finding.notebook.removesuffix('.py')}, adding it to any parameters the launch "
        "already carries. Editing the notebook's SUPERSEDES_* mapping declares the same "
        "thing, but the paired .ipynb is stamped, so the edit returns STALE and owes a "
        "full re-render; only edit the source for a notebook that has not run yet."
    )


# `_undeclared_heads` 无法确定某代次归属哪个 Notebook 时记录的值。
_UNATTRIBUTED = "-"


def launch_parameters(notebook_findings: Sequence[Finding]) -> list[str]:
    """列出单个 Notebook 一次启动所需的全部参数，采用 `nb-run.sh` 接受的形式。

    对任何需要补充多个条目的 Notebook，逐条发现给出的修复行都是错误的；
    大多数需要补充条目的 Notebook 都缺两项。Papermill 通过替换 Notebook 的绑定来注入参数，
    因此带有 `SUPERSEDES_SETS:json='{"a": "live"}'` 的启动会丢掉 Notebook 声明的所有其他键，
    使它们都变为未声明，于是又在相同拟合之后、同一个本想修复的冻结阶段遭到拒绝。

    2026-09-14 对 `us_equities_panel` 的实测显示：`07_gbm` 需要六个 `SUPERSEDES_SETS`
    条目（两个落后于头部、四个未声明），以及标量 `SUPERSEDES_POPULATION`；
    `08_tabular_dl`、`09_dl_nlinear`、`10_dl_lstm`、`13a_pca` 和 `13b_ipca` 各需要两个条目。
    若逐字照着单键修复行操作，每个 Notebook 最后都只带有一个键。

    出于同样原因，映射应带有 Notebook 声明的每个键，而非仅包含被拒绝的键。
    对已经是当前代次的键，`"live"` 也是正确值：它解析到最新代次，正是该键已经指向的目标。

    排除 `SUPERSEDES_CAUSAL`。`causal_supersedes` 只有在声明是当前因果身份时才提供它，
    而哨兵值从来不属于这种身份，因此总会被扣下。
    """
    by_parameter: dict[str, list[Finding]] = {}
    for finding in notebook_findings:
        if finding.parameter == _CAUSAL_NAME or finding.status in {"unresolved", "no-registry"}:
            continue
        by_parameter.setdefault(finding.parameter, []).append(finding)
    parameters = []
    for parameter, group in sorted(by_parameter.items()):
        labelled = sorted({f.label for f in group if f.label})
        if labelled:
            mapping = json.dumps({label: SUPERSEDES_LIVE for label in labelled})
            parameters.append(f"{parameter}:json='{mapping}'")
        else:
            parameters.append(f"{parameter}={SUPERSEDES_LIVE}")
    return parameters


def launch_line(case_study: str, notebook: str, parameters: Sequence[str]) -> str:
    return f"  nb-run.sh {case_study} {notebook.removesuffix('.py')} " + " ".join(parameters)


def _print_launch_lines(findings: Sequence[Finding], stream) -> None:
    """在逐项发现详情之后，为每个需要补充声明的 Notebook 提供一条可运行命令。

    逐项修复行说明单个条目哪里有问题；这里说明应输入什么，而且并非简单拼接那些行：
    需要补充多个条目的 Notebook 必须把它们放在一个映射中，
    因为 Papermill 会替换 Notebook 的绑定，而非合并进去。`launch_parameters` 解释了实测情况。
    """
    owing: dict[tuple[str, str], list[Finding]] = {}
    for finding in findings:
        if finding.notebook == _UNATTRIBUTED:
            # `_undeclared_heads` 无法确定哪个 Notebook 冻结某代次时会写入此值。
            # 此时无法指定启动命令；将这类发现汇总到一条命令中，会把来自不同 Notebook 的条目放进同一个映射。
            # 仍打印逐项发现详情，只是不提供命令。
            continue
        owing.setdefault((finding.case_study, finding.notebook), []).append(finding)
    lines = []
    for (case_study, notebook), group in sorted(owing.items()):
        if not any(f.refused_at_the_freeze or f.status == "undeclared" for f in group):
            continue
        parameters = launch_parameters(group)
        if parameters:
            lines.append(launch_line(case_study, notebook, parameters))
    if not lines:
        return
    print(
        "\nThe launch each of these needs. Every entry a notebook declares is in its "
        "mapping, not only the refused ones: papermill REPLACES the binding rather than "
        "merging into it, so a mapping carrying one key makes every other key undeclared "
        "and refused at the same freeze.\n",
        file=stream,
    )
    for line in lines:
        print(line, file=stream)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case-study", default=None, help="check one instead of all")
    parser.add_argument(
        "--notebook",
        default=None,
        help=(
            "the stem of the notebook being launched. Every finding is still reported; only "
            "this notebook's decide the exit status. A run reads its own SUPERSEDES_* values "
            "and no others, so a sibling's refused literal cannot refuse it - and the waiver "
            "that clears the false refusal also switches off the true one. Requires "
            "--case-study."
        ),
    )
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=default_artifacts_root(),
        help="where the per-case-study run_log/ directories live",
    )
    parser.add_argument("--json", action="store_true", help="emit findings as JSON")
    parser.add_argument(
        "--require-declarations",
        action="store_true",
        help=(
            "exit non-zero when a live candidate-set generation is declared nowhere. Off by "
            "default and meant for the launch of the case study being queued: the declaration "
            "is resolved in the worktree at launch, not committed ahead of the run, so a "
            "notebook on main is expected to name only what it has already replaced."
        ),
    )
    parser.add_argument(
        "--allow-stale-supersedes",
        action="store_true",
        help=(
            "report stale literals without failing. For a run whose membership is unchanged, "
            "where the literal is never read. Deliberately not a general --force: one gate, "
            "named after what it waives."
        ),
    )
    args = parser.parse_args(argv)

    if args.notebook and not args.case_study:
        parser.error("--notebook scopes within one case study; pass --case-study too")

    findings = check_all(
        repo_root=REPO_ROOT, artifacts_root=args.artifacts_root, only=args.case_study
    )

    if args.notebook:
        # 若案例研究中不存在指定的文件主名，则拒绝，而非将范围限定为空。
        # 否则，拼写错误会使所有发现都不构成失败，并报告未经验证的通过，
        # 这正是本检查器要捕捉的缺陷。
        directory = REPO_ROOT / "case_studies" / args.case_study
        if not (directory / f"{args.notebook}.py").is_file():
            parser.error(f"no case_studies/{args.case_study}/{args.notebook}.py to scope to")

    if args.json:
        print(json.dumps([asdict(f) for f in findings], indent=1))
    else:
        for finding in findings:
            print(
                f"{finding.status.upper():<11} {finding.case_study}/{finding.notebook}  "
                f"{finding.declared}"
            )
            print(f"            {finding.detail}")
        undeclared_count = sum(f.status == "undeclared" for f in findings)
        checked = len(findings) - undeclared_count
        refused = sum(f.refused_at_the_freeze for f in findings)
        behind = sum(f.status == "behind" for f in findings)
        print(
            f"\n{checked} declared literal(s); {refused} refused at the freeze "
            f"({behind} of them one generation behind); "
            f"{undeclared_count} live generation(s) declared nowhere"
        )

    refused = [f for f in findings if f.refused_at_the_freeze]
    if args.notebook:
        # 无论如何都报告，只缩小会影响退出状态的范围。同目录其他 Notebook 中被拒绝的字面量是真实问题，
        # 会使冻结其成员的运行失败；对正在安排运行链的人，此时修复无需额外运行成本，
        # 因此不报告就会错过唯一的低成本时机。它只是不导致本 Notebook 失败。
        stale = [f for f in refused if f.notebook == f"{args.notebook}.py"]
        siblings = [f for f in refused if f not in stale]
    else:
        stale, siblings = refused, []
    unresolved = [f for f in findings if f.status == "unresolved"]
    undeclared = [f for f in findings if f.status == "undeclared"]

    if siblings:
        print(
            f"\n{len(siblings)} refused literal(s) elsewhere in {args.case_study}. This run "
            f"reads only {args.notebook}'s own declarations, so this does not block this run - "
            "it blocks the run that freezes each of these, after that run's fit:\n",
            file=sys.stderr,
        )
        for finding in siblings:
            print(f"  {finding.notebook}  {finding.declared}  ({finding.status})", file=sys.stderr)

    if undeclared:
        # 这是代价高昂的情况。失效字面量至少让读者知道沿革存在；缺失声明却看起来像“无须检查”，
        # 每项字面量检查都会通过，因此 `us_equities_panel/06_linear` 到注册时
        # 已经付出了登记时长合计 19.2 小时的拟合成本。
        print(
            f"\n{len(undeclared)} live candidate-set generation(s) that no declaration names. "
            "Each is refused at the freeze - after the fit - on the next run that moves its "
            "members:\n",
            file=sys.stderr,
        )
        for finding in undeclared:
            print(
                f"  {finding.case_study}: {finding.label}\n"
                f"      {finding.detail}\n"
                f"      {undeclared_fix(finding)}",
                file=sys.stderr,
            )

    for finding in unresolved:
        # 警告，但绝不阻塞。因“我无法解析”而拒绝，就等于检查器声称知道它并不知道的事实。
        print(
            f"\nUNRESOLVED case_studies/{finding.case_study}/{finding.notebook}\n"
            f"      {finding.parameter} = {finding.declared!r}\n"
            f"      {finding.detail}",
            file=sys.stderr,
        )

    # 在第一个提前返回之前打印，使每条拒绝运行的路径都说明应输入什么。
    # `--require-declarations` 在下方两行处返回，过去未打印就返回；
    # 这却是最需要命令的路径，因为它会阻断运行链。下方处理被拒绝字面量的区块
    # 在末尾打印命令，便于阅读；但只有存在被拒绝的字面量且未传入 `--allow-stale-supersedes`
    # 时才会到达该区块，而 `--require-declarations` 在它之前就返回。
    # 其他所有需要提供命令的路径都在这里打印，包括仅有未声明项的警告；
    # 该警告不拒绝任何运行，此时也正是读者能以低成本处理问题的时候。
    returns_above_the_stale_block = bool(undeclared) and args.require_declarations
    stale_block_prints_them = (
        bool(stale) and not args.allow_stale_supersedes and not returns_above_the_stale_block
    )
    launch_printed = False
    if (undeclared or stale) and not stale_block_prints_them:
        _print_launch_lines(findings, sys.stderr)
        launch_printed = True

    if undeclared and args.require_declarations:
        print(
            "\nRefusing because --require-declarations was passed.",
            file=sys.stderr,
        )
        return 1

    if stale and not args.allow_stale_supersedes:
        # 面向即将安排运行链的人，因为只有此时处理无需额外运行成本。编辑字面量会使配对的 .ipynb 过时，
        # 而唯一被允许的提交方式会丢弃其输出，导致一次实际生成的结果丢失，除非本来就要重新运行。
        # 对此人而言，正是如此。
        print(
            "\nA refused literal does not make any committed output wrong, and it does not "
            "fail every run: an unchanged re-run returns the published population without "
            "ever reading it. It fails the run whose membership MOVES - which is the refit "
            "you are about to queue - after that run has paid for its fit:\n",
            file=sys.stderr,
        )
        for finding in stale:
            if finding.remedy and finding.label:
                # 按标签声明采用映射，而且 Notebook 会拟合多个标签，因此 `supersedes_for` 会拒绝单独一个哈希。
                # 若用修复值替换整个声明，就会破坏本提示原本要挽救的运行。
                fix = (
                    f"replace the {finding.label!r} entry in the mapping with "
                    f'"{finding.remedy}", leaving the other entries as they are'
                )
            elif finding.remedy:
                fix = f'set it to "{finding.remedy}"'
            else:
                fix = "look up the current identity for the label this notebook fits"
            reading = "is dead" if finding.status == "stale" else "is one generation behind"
            print(
                f"  case_studies/{finding.case_study}/{finding.notebook}\n"
                f"      {finding.parameter} = {finding.declared!r} {reading}\n"
                f"      {finding.detail}\n"
                f"      fix: {fix}",
                file=sys.stderr,
            )
        if any(f.parameter != _CAUSAL_NAME for f in stale):
            # 只针对沿革声明。`causal_supersedes` 根据 `current_causal_identities` 解析，
            # 只有声明属于其中一个身份时才提供它；因此哨兵值从来不是当前身份，总会被扣下。
            # 读者若将它粘贴到那里，会在 DML 拟合和每次安慰剂重新拟合之后被拒绝，
            # 这正是本提示要避免的代价。
            print(
                '\nFor the population and candidate-set declarations, paste "live" rather '
                "than the hash. A hash is a quotation of a value the registry moves on every "
                "publish, so pasting the current one buys you until the next run of whatever "
                'freezes it; "live" names the lineage instead and is resolved against the '
                "registry at run time, so it is correct for a clean clone too.",
                file=sys.stderr,
            )
        if any(f.parameter == _CAUSAL_NAME for f in stale):
            print(
                f"\n{_CAUSAL_NAME} takes no sentinel: `causal_supersedes` offers a declaration "
                "only when it is a current identity for the label, so paste the hash named "
                "above.",
                file=sys.stderr,
            )
        if not launch_printed:
            _print_launch_lines(findings, sys.stderr)
        print(
            "\nFix it now - you are about to pay for the run that re-renders the notebook "
            "you have to clear. If you know this run's membership is unchanged, so the "
            "literal is never read, pass --allow-stale-supersedes.",
            file=sys.stderr,
        )
        return 1
    if stale:
        print(
            f"\n{len(stale)} refused literal(s) allowed by --allow-stale-supersedes.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
