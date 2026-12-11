"""Provenance stamp + sync gate for paired ``.py``/``.ipynb`` notebooks.

A committed ``.ipynb`` should be the *current* ``.py`` executed in a real
environment with production parameters — not a stale render, not a TEST-mode run,
not a run in an environment missing a dependency (e.g. CUDA-LightGBM). This module
stamps that fact into the notebook and provides a gate that rejects violations, so
"edited the ``.py``, ran TEST or the wrong env, committed a stale ``.ipynb``" is
caught mechanically instead of by review.

The stamp lives in ``nb.metadata["ml4t_provenance"]``::

    source_py_blob : git blob hash of the paired .py at execution time
    outputs_digest : digest over the outputs the run left in the notebook
    library_digest : digest over the repository code the paired .py imports
    executed_at    : ISO-8601 timestamp
    executor       : environment label (e.g. "ml4t-gpu", "local-uv")
    production     : bool — True iff overrides preserve the full production surface
    parameters     : the papermill parameter overrides, as declared by the executor
    notes          : optional free text (e.g. "GPU libs: xgboost,lightgbm,catboost")

Where ``parameters`` comes from, and why it is not read out of the notebook
----------------------------------------------------------------------------

``metadata.papermill.parameters`` cannot answer "was *this* run parameterized".
Two mechanisms make it a fossil, both reproducible:

1. Papermill does not clear it. Re-executing with no overrides leaves the previous
   run's dict in place next to a freshly written ``start_time``, so the timestamps
   describe the new run and the parameters describe an older one.
2. ``jupytext --sync`` rebuilds the cell list from the ``.py`` and so removes the
   ``injected-parameters`` cell, but notebook-level ``metadata`` survives
   untouched. The marker that belongs to the run is deleted and the stale one is
   kept.

So the executor states the parameters and the stamp records that statement:
``--production`` for an unparameterized run, or ``--parameters '<json>'``. One of
the two is required; this tool never infers.

That choice is about what the run carried, not about what tier it was. ``production``
is computed from the parameters, not from their absence: a run whose every override is
in ``PRODUCTION_SAFE_PARAMETERS`` stamps as production too. A canonical run that must
carry an override - ``SUPERSEDES_POPULATION`` on a re-run into a changed population -
declares it with ``--parameters`` and is still production. ``--production`` is
shorthand for the empty set, not a claim the tool would otherwise have to weigh.

Where the notebook *does* carry evidence of its own execution — papermill's
``injected-parameters`` cell, which lives in the cell list and is rewritten by
every parameterized run — ``stamp`` cross-checks the declaration against it and
refuses to write a stamp that contradicts it. Stamping also rewrites
``metadata.papermill.parameters`` to the declared set, so the fossil cannot
outlive the stamp and disagree with it later.

What the three digests each answer, because they are easy to confuse
--------------------------------------------------------------------

``source_py_blob`` answers "has the paired ``.py`` changed since somebody stamped
this". For a long time that was the whole gate, and it left two ways for a
superseded result to reach ``main`` with every check green.

``outputs_digest`` answers "are these the outputs that run produced". A notebook
whose ``.py`` is untouched passed the staleness check carrying outputs from any
earlier run. Computed over the parsed structure with every ``execution_count`` and
every figure ``alt`` removed, so re-running to the same values, reformatting the
JSON, folding in a prose edit and correcting alt text do not move it - the last
because ``alt_text_only_drift`` already forgives that edit, on the proven grounds
that re-executing cannot change the image.

The digest is written from whatever is on disk at stamp time, so it cannot by
itself catch a run that never wrote the file - ``nbconvert --execute --inplace``
under ``nohup ... &`` exits 0 and does exactly that, and the resulting stamp agrees
with itself forever. ``unwritten_run`` catches it at the only moment the state is
still visible: the ``.py`` moved and the outputs are byte-identical to what the
previous stamp recorded. ``--allow-unchanged-outputs`` answers it for a notebook
genuinely deterministic enough that the change altered nothing it prints.

``library_digest`` answers "did this run use the code that is here now". The
numbers in a case study are computed in ``case_studies/utils/*.py``, which
``source_py_blob`` never covered: #606 changed ``causal.py`` under all nine case
studies at once and the committed stamps went on claiming runs whose outputs
described code no longer in the tree. It digests the repository files the paired
``.py`` imports transitively, keyed by path as well as content.

Gate (``check``): for every tracked ``.ipynb`` that HAS a stamp,

* ``source_py_blob`` must equal ``git hash-object`` of the current paired ``.py``
  (else the ``.py`` changed since the notebook was executed — STALE),
* ``outputs_digest``, where the stamp records one, must match the notebook's
  current outputs (else the stored results are not the ones the stamped run
  produced — OUTPUTS CHANGED),
* ``library_digest``, where the stamp records one, is compared and *reported*
  rather than failed (LIBRARY DRIFT). Failing it would block at least five
  notebooks across three case studies on the day it lands, and that is a separate
  decision from being able to see the drift at all,
* a stamp carrying neither digest predates them both and is counted, not failed:
  every stamp written before they existed lacks them, and none of those notebooks
  has the defect the fields exist to catch,
* ``production`` must be True (else a TEST-mode run was committed),
* some code cell must show it ran - an output or an execution count (else the stamp
  is over a render nothing produced — HOLLOW), and
* the stamp must not contradict a committed ``injected-parameters`` cell (else the
  notebook was re-executed with overrides after it was stamped).

Two states are legal at commit time, and the second is what keeps the workflow
linear:

1. **Stamped and in sync** — the notebook is its current ``.py``, executed in
   production. The checks above apply.
2. **Cleared** — no stamp and no outputs. It makes no claim about a run, so there
   is nothing to be stale. ``clear`` puts a notebook in this state. Edit the
   ``.py``, ``jupytext --sync``, ``clear``, commit; execute later and the stamp and
   the checks come back. Without this the gate has no legal path for a correction
   to an already-executed notebook, because clearing the stale stamp read as
   DE-STAMPED and keeping it read as STALE.

The state the gate must still reject is the one that looks like (2) but claims (1):
a stamp over a notebook showing no trace of execution — a render rebuilt from the
``.py`` and re-stamped without a run behind it. That is HOLLOW and it fails.

Notebooks WITHOUT a stamp are reported as "unverified" but do not fail unless
``--strict`` is passed. This is deliberate: adoption is gradual — stamp notebooks
as they are re-run through the canonical path, and the gate enforces only where
provenance exists. Flip to ``--strict`` once the backfill is complete.

**Where this gate runs.** In two places, asking two different questions. The pre-commit hook
runs it over the *staged* files, so a notebook another session left dirty does not block an
unrelated commit. CI runs it over the *change*: ``check --since <base>`` on a pull request,
over the notebooks that pull request touches, and on a push to ``main`` against the previous
tip. A stale render only reaches a reader through a merge, and until CI ran this the gate
never covered a merge at all - it fired on every local commit and on nothing that publishes.

Usage::

    uv run python .github/scripts/notebook_provenance.py stamp <nb.ipynb> --executor ml4t-gpu --production
    uv run python .github/scripts/notebook_provenance.py stamp <nb.ipynb> --executor ml4t-gpu --parameters '{"MAX_SYMBOLS": 5}'
    uv run python .github/scripts/notebook_provenance.py stamp <nb.ipynb> --executor ml4t-gpu --production --notes "..."
    uv run python .github/scripts/notebook_provenance.py clear <nb.ipynb>  # commit it unexecuted
    uv run python .github/scripts/notebook_provenance.py check          # gate (stamped-only)
    uv run python .github/scripts/notebook_provenance.py check --strict  # also fail on unverified
    uv run python .github/scripts/notebook_provenance.py check --since origin/main  # this branch only
    uv run python .github/scripts/notebook_provenance.py check --since <tip> --no-merge-base  # a push
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SKIP_PARTS = {"_reference", ".venv", ".git", ".ipynb_checkpoints"}
STAMP_KEY = "ml4t_provenance"
INJECTED_TAG = "injected-parameters"


class _ValidatedByConsumer:
    """本检查有意不核验其取值的覆盖参数。

    允许列表通常会将每个名称固定到唯一能保留完整生产执行范围的值，
    因为下游不会发现另一个值带来的问题：``FORCE_RETRAIN=False`` 会静默复用缓存拟合，
    后续检查也不会察觉。

    这是第二类允许列表条目，而非第二个条目。添加名称并固定取值，表示“此覆盖参数取该值时无害”；
    用此标记则表示“本检查根本不适合核验此覆盖参数”。参数只有同时满足以下两项才能获得标记：

    1. 无论取何值，都不能缩减执行范围。它添加的是声明，而非减少工作，
       这使它区别于 ``FORCE_RETRAIN=False``。
    2. 消费此参数的代码会直接拒绝错误值，因此没有遗漏检查，
       只是将检查移到真正能够完成的位置。对于承载身份的值，本检查本来也无法判定：
       正确值取决于运行时 registry 状态，提交钩子无法取得该状态。

    必须两项都满足，而非任一项。今后以此为先例的豁免必须证明两项都成立；
    不满足第一项的名称，只是给缩减运行披上了声明的外衣。
    """

    def __repr__(self) -> str:  # pragma: no cover - 仅用于诊断
        return "<validated by the consumer>"


VALIDATED_BY_CONSUMER = _ValidatedByConsumer()

PRODUCTION_SAFE_PARAMETERS: dict[str, object] = {
    "FORCE_REBACKTEST": True,
    "FORCE_RETRAIN": True,
    "USE_CACHE": False,
    # 指定本次运行替代的模型总体；重新运行并改变总体时，research/population.py 要求此声明，由人显式设置。
    # 它增加声明，而非减少工作，因此不能缩减运行；除非它与当前总体哈希精确相等，否则 population.py 抛出错误。
    "SUPERSEDES_POPULATION": VALIDATED_BY_CONSUMER,
    # 本次运行使其退役的因果身份。形式与 SUPERSEDES_POPULATION 相同，理由也相同：
    # 它增加声明，而非减少工作，因此不能缩减运行；若哈希不是同一标签的当前规范身份，
    # register_causal_run 就会拒绝。
    "SUPERSEDES_CAUSAL": VALIDATED_BY_CONSUMER,
    # The candidate-set generations this run retires, as a mapping of set name to the
    # generation it supersedes. Same shape as the two above and admitted for the same
    # reason: it adds declarations rather than removing work, so it cannot reduce the run,
    # and `candidate_set_supersedes` withholds anything that does not resolve to the tip
    # while `CandidateSet.create` refuses a hash it did not require and names the one it
    # did. Its absence was the expensive kind of omission. The supersedes gate tells a
    # reader to declare an undeclared generation before launching, every freezing notebook
    # that has already run is stamped, and a source edit therefore returns STALE and owes a
    # full re-render - costed at 44.15 h across the five `us_equities_panel` notebooks that
    # freeze the twelve live generations. Without this entry the
    # launch-time route was not an escape from that: the run would take the scratch-copy
    # path and the reader-facing notebook would still show the run this one replaced, which
    # is the failure the `SUPERSEDES_POPULATION` comment in `nb-run.sh` describes.
    "SUPERSEDES_SETS": VALIDATED_BY_CONSUMER,
    # 替换窗口已有的留出集评估，而非再添加一个。它会删除行，因此需要说明为何应列在这里：
    # 它不能减少运行的计算，重新拟合、注册和每项检查仍会发生；删除的行也已经由 Notebook 确认为
    # 同一窗口中被替代的代次。没有它，改变所有训练身份的修正虽然可以计算，
    # 却永远无法延续到留出集，因为唯一途径只能是为一次运行修改 Notebook 源码，随后再改回去。
    "REPLACE_HOLDOUT": True,
}


def _coerce_bool(value: object) -> bool | None:
    """将 Papermill CLI 中类似布尔值的输入转换为布尔值。

    同一覆盖参数可以通过 YAML 参数文件以 ``True`` 传入本模块，
    通过 ``papermill -p`` 以 ``"true"`` 传入（它会将所有内容转成字符串），
    或通过 JSON 声明以 ``1`` 传入。三者表示同一次运行，
    因此 ``1`` 和 ``"1"`` 必须以相同方式转换；否则一个会被视为布尔值，
    另一个却被视为字符串 ``"1"``，比较时就会报告并不存在的矛盾。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    return None


def production_parameters(parameters: dict[str, object]) -> bool:
    """覆盖参数是否保留完整的生产执行范围。

    这并不等于“没有覆盖参数”。规范运行可以合理地参数化；
    之所以仍是生产运行，是因为每个覆盖参数都保留了完整执行范围。
    未列出的名称无论取何值，都不属于生产运行。
    """
    for name, value in parameters.items():
        if name not in PRODUCTION_SAFE_PARAMETERS:
            return False
        expected = PRODUCTION_SAFE_PARAMETERS[name]
        if expected is VALIDATED_BY_CONSUMER:
            continue
        if _coerce_bool(value) is not expected:
            return False
    return True


def _normalize_value(value: object) -> tuple[str, object]:
    """带标签的标量形式：``("bool", …)``、``("num", …)`` 或 ``("str", …)``。

    标签用于区分 ``True`` 和数字 1。Python 认为它们相等，因为 ``bool`` 是 ``int`` 的子类；
    因此不带标签的形式会让数字覆盖参数匹配布尔覆盖参数。

    数字按 ``Decimal`` 而非 ``float`` 比较，使大于 2**53 的两个不同整数仍能区分。
    浮点数先经过 ``str``，因此字面量 ``0.1`` 会匹配字符串 ``"0.1"``，而非其二进制展开值。
    NaN 和正负无穷按小写文本比较，因为 Decimal NaN 不等于自身，
    而非有限值的每种形式都必须归一到同一形式。
    """
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float, str)):
        text = str(value).strip()
        try:
            number = Decimal(value if isinstance(value, int) else text)
        except (InvalidOperation, ValueError):
            return ("str", text)  # 根本不是数字
        if number.is_finite():
            return ("num", number)
        # Decimal 自身的写法提供了规范形式，使 `inf`、`Infinity` 和 `float("inf")`
        # 一致，也使 NaN 能与自身比较为相等。
        return ("str", str(number).lower())
    return ("str", str(value))


def _normalize_parameters(parameters: dict[str, object]) -> dict[str, object]:
    """参数集的可比较形式。

    Papermill 的 ``-p`` 会将每个值转成字符串，因此同一覆盖参数通过 YAML 文件传入时为 ``True``，
    通过 CLI 传入时则为 ``"true"``。规范化后两者可以相等，
    从而不会将声明误报为与记录同一次运行的注入单元格矛盾。

    只有 ``PRODUCTION_SAFE_PARAMETERS`` 中的参数按布尔值读取。
    其他名称都保留自身类型，因此 ``MAX_SYMBOLS = 1`` 仍与声明的
    ``{"MAX_SYMBOLS": true}`` 矛盾，却匹配 ``{"MAX_SYMBOLS": "1"}``。
    """
    out: dict[str, object] = {}
    for name, value in parameters.items():
        if name in PRODUCTION_SAFE_PARAMETERS:
            coerced = _coerce_bool(value)
            if coerced is not None:
                out[name] = ("bool", coerced)
                continue
        out[name] = _normalize_value(value)
    return out


def injected_parameters(nb: dict) -> dict[str, object] | None:
    """Papermill 注入*本次*执行的参数；未注入时返回 None。

    Papermill 会写入带 ``injected-parameters`` 标签的单元格，每个覆盖参数对应一条字面赋值。
    与 ``metadata.papermill.parameters`` 不同，它存在于单元格列表中，因此不会脱离所属运行而残留：
    参数化运行会重写它，``jupytext --sync`` 则会连同其他不在配对 ``.py`` 中的单元格一起丢弃它。
    即使某个单元格只是上次运行遗留的，它仍会在后续运行中执行，值无论如何都已生效；
    因此它是关于已提交输出的证据，而元数据块不是。

    没有此类单元格时返回 None，这是未参数化运行*以及*任何之后同步过的 Notebook 的常见形式。
    因此，缺失不能证明是生产运行，这也正是执行者必须作出声明的原因。
    """
    cells = [
        c for c in nb.get("cells", []) if INJECTED_TAG in (c.get("metadata", {}).get("tags") or [])
    ]
    if not cells:
        return None
    source = cells[-1].get("source", "")
    if isinstance(source, list):
        source = "".join(source)
    params: dict[str, object] = {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return params
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        try:
            params[target.id] = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            params[target.id] = _non_literal_value(node.value)
    return params


def _non_literal_value(node: ast.expr) -> object:
    """为 ``literal_eval`` 不接受的注入赋值确定取值。

    Papermill 将非有限浮点数写成调用 ``float('nan')``，因此必须将该形式还原为数字，
    才能与声明的 ``float("nan")`` 比较。其他内容均按其自身源文本比较。
    """
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"float", "int"}
        and len(node.args) == 1
        and not node.keywords
    ):
        constructor = float if node.func.id == "float" else int
        try:
            return constructor(ast.literal_eval(node.args[0]))
        except (ValueError, TypeError):
            pass
    return ast.unparse(node)


def iter_notebooks() -> list[Path]:
    out = []
    for p in REPO_ROOT.rglob("*.ipynb"):
        if SKIP_PARTS & set(p.parts):
            continue
        if p.name.startswith("_executed_") or p.name.startswith("_lock_"):
            continue
        out.append(p)
    return sorted(out)


def _changed_paths(ref: str, merge_base: bool, diff_filter: str | None = None) -> list[str]:
    """相对于 ``ref`` 发生变化的仓库相对路径，可按变化类型筛选。

    使用 ``-z``，因为检查不能仅因 Notebook 名称含空格就漏掉它。
    普通 ``--name-only`` 会为此类路径加引号，``.split()`` 又会将其拆成无法匹配任何后缀的片段，
    使 Notebook 掉出范围、未经检查就通过；这是检查绝不能发生的情况。

    出于另一方向上的同一原因，使用 ``--no-renames``：重命名检测只报告目标路径，
    因此移动 ``.py`` 会隐藏原路径，而原路径对应的 Notebook 此时已经过时。
    所以在此将重命名表现为一次删除加一次新增。
    """
    spec = f"{ref}...HEAD" if merge_base else f"{ref}..HEAD"
    cmd = ["git", "diff", "--name-only", "-z", "--no-renames"]
    if diff_filter:
        cmd.append(f"--diff-filter={diff_filter}")
    cmd.append(spec)
    out = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    return [name for name in out.split("\0") if name]


def notebooks_orphaned_since(ref: str, merge_base: bool = True) -> list[str]:
    """本次改动使其失去源文件的 Notebook：``.py`` 被删除，``.ipynb`` 却保留。

    这是本检查要捕捉的最严重的过时形式：源文件已不存在的呈现结果永远无法重新生成。
    :func:`check_all` 却看不到，因为其 ``paired_py() is None`` 分支无法区分
    刚失去配对源文件的 Notebook 与从未配对的 Notebook。
    仓库中有意保留了未配对的 Notebook，因此必须从差异而非目录树中作出区分。
    """
    orphaned: list[str] = []
    for name in _changed_paths(ref, merge_base, diff_filter="D"):
        if not name.endswith(".py"):
            continue
        nb = (REPO_ROOT / name).with_suffix(".ipynb")
        if nb.exists() and not (SKIP_PARTS & set(nb.parts)):
            orphaned.append(f"{nb.relative_to(REPO_ROOT)} (deleted source: {name})")
    return sorted(orphaned)


def notebooks_changed_since(ref: str, merge_base: bool = True) -> list[Path]:
    """相对于 ``ref``，本次改动需要负责的 Notebook。

    若改动编辑了 Notebook 或其配对 ``.py``，就需要对该 Notebook 负责，
    因为改动 ``.py`` 正是使已呈现 Notebook 过时的原因。
    未被触碰的 Notebook 属于其他人的责任范围。

    ``merge_base`` 决定要回答哪个问题。对拉取请求，问题是“本分支在基线之上增加了什么”，
    因此差异从共同祖先开始（``ref...HEAD``），期间已进入基线的提交不属于本分支的问题。
    对推送，问题是“已发布的目录树将变成什么”，因此必须与前一个分支顶端本身比较（``ref..HEAD``）：
    强制推送可能相对该顶端回退一个 Notebook，而从共同祖先比较却完全看不到。
    """
    owned: set[Path] = set()
    for name in _changed_paths(ref, merge_base):
        path = REPO_ROOT / name
        if path.suffix == ".ipynb":
            owned.add(path)
        elif path.suffix == ".py":
            nb = path.with_suffix(".ipynb")
            if nb.exists():
                owned.add(nb)
    return sorted(p for p in owned if p.exists() and not (SKIP_PARTS & set(p.parts)))


def paired_py(nb_path: Path) -> Path | None:
    """与本 Notebook 按 Jupytext 配对的 .py（同目录、同主名）；不存在时返回 None。"""
    cand = nb_path.with_suffix(".py")
    return cand if cand.exists() else None


def git_blob(path: Path, *, write: bool = False) -> str:
    """文件当前内容（工作树）的 Git blob SHA-1。

    ``write=True`` 还会将对象写入存储；每个将哈希记录到**来源记录中**的调用者都会传入此值。
    来源记录指定 blob，是为了让后续命令可以获取它并比较代码单元格；
    只哈希而不存储，就会记下一个尚不存在的对象名称，直到 ``.py`` 被暂存或提交时对象才会出现。

    在此之前，每条解析来源记录的命令都会失败，且错误消息会说“Re-run it”，
    这是面对缺失松散对象时成本最高的答复。2026-09-11，同一天有两批工作遇到此问题，
    而第二种形式会连续触发：成功的 ``sync-prose`` 将来源记录更新到新 blob，
    同一会话中的下次同步却会拒绝上一次刚写入的 SHA。
    ``nb-run`` 执行的是工作树，因此已执行的 ``.py`` 从未以当时执行版本提交，
    是任务进行中的正常状态，而非错误。

    比较不需要存储对象，因此 ``check`` 和 ``library_digest`` 不启用写入，
    避免每轮扫描都为每个源文件写入一个松散对象。未被引用的 blob 会在宽限期后被 ``git gc`` 清理，
    而到那时，它描述的 ``.py`` 早已提交并使其可达。
    """
    return subprocess.run(
        ["git", "hash-object", *(["-w"] if write else []), str(path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


# Papermill 自身的单元格不会保留到提交中：`nb-run.sh` 先写入来源记录，因为写入器需要将
# 参数声明与此单元格交叉核对；随后才删除单元格，并赶在 `jupytext --sync` 将参数值写进配对 `.py` 之前。
# 两处顺序都有意如此，都不能移动。但这会使摘要比已提交 Notebook 多包含一个代码单元格，
# 因而每次参数化生产运行都会对从未被改动的 Notebook 报告 OUTPUTS CHANGED。
# 2026-09-07 的 etfs/18_holdout_predictions 就曾如此，唯一覆盖参数是生产安全的 REPLACE_HOLDOUT。
# 此处排除该单元格，才能让摘要描述提交时的 Notebook，而这也是其他地方实际读取的唯一形式。
INJECTED_PARAMETERS_TAG = "injected-parameters"


def outputs_digest(nb: dict) -> str:
    """按单元格顺序，对本 Notebook 保存的输出计算摘要。

    ``source_py_blob`` 回答“自有人写入来源记录后，``.py`` 是否发生变化”，
    这与“这些输出是否来自那次运行”不是同一个问题。``.py`` 未改动的 Notebook
    可以带着任何更早运行的输出通过过时检查，包括已被替代的运行；过时结果确实曾这样进入 ``main``：
    在 ``nohup ... &`` 下运行 ``nbconvert --execute --inplace``，以状态码 0 退出却未重写 Notebook，
    随后智能体为仍保留上次运行输出的文件写入了来源记录。

    对解析后的结构而非文件字节计算，因此重新排版、调整缩进或采用不同的 ``json.dumps`` 都不会改变摘要。
    去除每个 ``execution_count``：内核会在每次运行时重新编号，
    ``strip_papermill_cell_metadata`` 等工具也可能清除它们，两者都不会改变 Notebook 报告的任何数值。

    排除 Markdown 单元格，原因与 ``sync-prose`` 存在的原因相同：讲解文本不承载输出，
    因此将讲解修改合入已执行 Notebook，不得使运行记录失效。
    """
    payload = [
        _normalized_outputs(c.get("outputs") or [])
        for c in _code_cells(nb)
        if INJECTED_PARAMETERS_TAG not in (c.get("metadata") or {}).get("tags", [])
    ]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _code_cells(nb: dict) -> list[dict]:
    return [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]


# 在哈希前去除。`execution_count` 是内核计数，每次运行重新编号，元数据清理器也会清除它，
# 它不代表 Notebook 报告的任何数值。`alt` 是图表替代文本；由于已证明重新执行不会改变图像，
# `alt_text_only_drift` 已允许 `.py` 中的此类修改，而且所允许的流程也要求同时修正对应输出元数据。
# 若对替代文本计算哈希，文档规定的修正就会被视为结果变化，重写四句话也要付出 90 分钟重运行成本，
# 而本例外正是为了消除这个成本。
VOLATILE_OUTPUT_KEYS = frozenset({"execution_count", "alt"})


def _normalized_outputs(value: object) -> object:
    if isinstance(value, dict):
        return {
            k: _normalized_outputs(v) for k, v in value.items() if k not in VOLATILE_OUTPUT_KEYS
        }
    if isinstance(value, list):
        return [_normalized_outputs(v) for v in value]
    return value


def _module_candidates(module: str, from_dir: Path) -> list[Path]:
    """仓库本地 ``module`` 可能所在的位置，最具体的位置优先。

    有两个根目录，因为仓库采用两种导入机制。点分名称从仓库根目录解析
    （``case_studies.utils.causal``）。不带前缀的名称也从发起导入文件自身的目录解析，
    因为 ``sitecustomize`` 会将每个 ``NN_*`` 章节目录追加到 ``sys.path``；
    这正是章节中的 ``async_utils`` 能够被导入的唯一原因。
    """
    parts = module.split(".")
    # 点分名称也要检查两个根目录。`17_portfolio_construction/deepm/` 是章节目录中的真实包，
    # 因此 `import deepm.model` 相对于章节目录而非仓库根目录解析。
    # 只搜索根目录，曾使计算该章配置结果的代码完全未被纳入摘要。
    roots = [from_dir, REPO_ROOT]
    out: list[Path] = []
    for root in roots:
        base = root.joinpath(*parts)
        out += [base.with_suffix(".py"), base / "__init__.py"]
    return out


def _imported_modules(tree: ast.AST, py: Path) -> set[str]:
    """*py* 导入的模块名称，将相对导入解析为点分名称。"""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                # case_studies/utils/ 内的 `from . import x` 对应 case_studies.utils.x
                package = py.resolve().parent
                for _ in range(node.level - 1):
                    package = package.parent
                try:
                    prefix = ".".join(package.relative_to(REPO_ROOT).parts)
                except ValueError:
                    continue
                base = f"{prefix}.{node.module}" if node.module else prefix
            else:
                base = node.module or ""
            if not base:
                continue
            names.add(base)
            # `from case_studies.utils import causal` 在别名中而非 `node.module` 中指定模块，
            # 该别名正对应发生变化的文件。
            names.update(f"{base}.{a.name}" for a in node.names if a.name != "*")
    return names


def repo_local_sources(py: Path) -> list[Path]:
    """*py* 直接或间接导入的每个仓库文件，按仓库相对路径排序。

    案例研究 Notebook 中的数值由 ``case_studies/utils/*.py`` 计算，而 ``source_py_blob`` 不覆盖这些文件。
    #606 一次修改了九个案例研究共用的 ``causal.py``，已提交来源记录却仍声称对应原来的运行，
    而其输出描述的代码已不在目录树中，其中就有 ``analysis_rows`` 从 88695 变为 88633 的情况。
    仓库中没有任何机制能回答“本次运行是否使用了当前这里的代码”，缺少这种机制本身就是发现。

    按设计只能尽力覆盖：通过 ``importlib``、插件 registry 或字符串名称到达的模块对 ``ast`` 不可见。
    它覆盖导入图，而案例研究辅助模块就在导入图中。
    """
    seen: set[Path] = set()
    queue = [py.resolve()]
    while queue:
        current = queue.pop()
        if current in seen or not current.is_file():
            continue
        seen.add(current)
        try:
            tree = ast.parse(current.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        for module in _imported_modules(tree, current):
            for candidate in _module_candidates(module, current.parent):
                if candidate.is_file():
                    queue.append(candidate.resolve())
                    break
    return sorted(p for p in seen - {py.resolve()} if _within_repo(p))


def _within_repo(path: Path) -> bool:
    try:
        path.relative_to(REPO_ROOT)
    except ValueError:
        return False
    return SKIP_PARTS.isdisjoint(path.parts)


def library_digest(py: Path) -> str:
    """对 *py* 直接或间接导入的仓库代码计算摘要。

    键同时包含路径与内容，因此移动模块也算漂移。空的导入图仍有摘要，
    从而区分“没有仓库本地导入”和“未记录”。
    """
    lines = [f"{p.relative_to(REPO_ROOT).as_posix()}:{git_blob(p)}" for p in repo_local_sources(py)]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


ALT_FUNCS = frozenset({"show_with_alt", "show_plotly_with_alt"})

# `_blank_alts` 为一次替代文本调用报告的内容。普通字面量返回其文本；
# 计算生成的替代文本返回按源顺序排列的文字片段，因为无法从源代码确定呈现后的字符串；
# 其他形式均不可确定，保留在 AST 转储中。
_AltText = str | tuple[str, ...] | None


def _alt_call_name(func: ast.expr) -> str | None:
    """普通 ``f(...)`` 或限定形式 ``mod.f(...)`` 中被调用的名称；其他情况返回 None。

    语料中两种形式都存在：``from utils.style import show_plotly_with_alt`` 产生普通调用，
    ``import utils.style as style`` 则产生限定调用。只匹配 ``ast.Name`` 会使限定形式不在例外范围内，
    因此即使修正了那里的图像说明，仍会被视为过时运行。
    """
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _percent_cells(src: str) -> list[tuple[str, str, str]]:
    """为每个 Jupytext percent 单元格返回（标记行、类型、正文）。

    有意比较单元格结构和原始源文本，而非 AST。AST 看不到三种会改变 Notebook 输出的情况：
    行末分号会抑制单元格自动显示；移动 ``# %%`` 会改变哪些代码共处一个单元格，
    从而改变单元格的最后一个表达式；修改单元格标签会改变其处理方式。
    三者都不会改变 AST，因此只比较 AST 会放过它们。
    """
    cells: list[tuple[str, str, list[str]]] = []
    marker, kind, buf = "", "code", []
    for line in src.splitlines(keepends=True):
        if line.startswith("# %%"):
            cells.append((marker, kind, buf))
            marker = line
            kind = "markdown" if "[markdown]" in line or "[raw]" in line else "code"
            buf = []
            continue
        buf.append(line)
    cells.append((marker, kind, buf))
    return [(m, k, "".join(b)) for m, k, b in cells]


def _code_bodies(src: str) -> list[str]:
    """*src* 的代码单元格正文，与 Notebook 的代码单元格一一对齐。

    ``_percent_cells`` 总会为首个 ``# %%`` 标记之前的内容生成一个开头条目；
    在 Jupytext percent 文件中，这部分是 YAML 头部注释。因为没有标记指定其他类型，
    它被标为 ``code``。它并非单元格，Notebook 中也没有对应项，因此将源正文与 Notebook 单元格
    配对遍历时会错位一项，并拒绝所有 Notebook。丢弃它是与 ``_percent_cells`` 的唯一区别，
    也决定了对齐能正常工作，还是静默拒绝履行职责。
    """
    cells = _percent_cells(src)
    # 必须既无标记，也无代码。Jupytext percent 文件在首个 `# %%` 前以 YAML 头部注释开头，
    # 此处丢弃的正是这部分。完全没有标记的独立代码片段也有空标记，但其正文就是第一个单元格；
    # 丢弃它会使后续每个单元格都错位一项，结果与其说是错误答案，不如说是全面拒绝，
    # 而在此全面拒绝会被理解为“没有 Notebook 符合条件”。
    if cells and cells[0][0] == "":
        body = cells[0][2]
        if all(not ln.strip() or ln.lstrip().startswith("#") for ln in body.splitlines()):
            cells = cells[1:]
    return [body for _, kind, body in cells if kind == "code"]


def _alt_literal_spans(arg: ast.expr) -> list[ast.Constant] | None:
    """替代文本参数中的字符串常量，分别标记为独立常量或 f-string 内常量。

    普通字面量是一个构成整个参数的常量。f-string——包括任一部分为 f-string 的隐式拼接——
    是 ``ast.JoinedStr``，其 ``values`` 将 ``Constant`` 文字与 ``FormattedValue`` 表达式交错存放；
    只有文字可以在不重新执行的情况下安全编辑。将 ``{leader['ic_mean']:+.3f}``
    改为 ``{leader['ic_std']:+.3f}`` 会改变替代文本对数据的陈述，因此表达式部分保留在 AST 转储中，
    改动表达式就会被判为过时，这正是应有的行为。

    其他形式返回 None，例如通过变量传入的替代文本；调用者应报告为无法确定，而非猜测。
    """
    if isinstance(arg, ast.Constant):
        return [arg] if isinstance(arg.value, str) else None
    if isinstance(arg, ast.JoinedStr):
        parts: list[ast.Constant] = []
        for value in arg.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value)
            elif not isinstance(value, ast.FormattedValue):
                return None
        return parts
    return None


def _alt_argument(node: ast.Call) -> ast.expr | None:
    """``ALT_FUNCS`` 调用的替代文本参数，无论按位置还是关键字传入。

    只读取 ``node.args[1]``，曾使 ``show_plotly_with_alt(fig, alt=...)`` 无法使用 ``sync-alt``：
    该调用只有一个位置参数，因此被跳过，替代文本未被置空，修正措辞就被当作普通源码漂移比较。
    作者看到的是 "code cell N differs for something other
    than an alt literal ... Re-run the notebook"，这是一条看似合理的错误答复，而非明显故障。
    这种错误代价高昂，因为它封住的正是文档规定的低成本修正路径。

    调用完全没有指定替代文本时返回 ``None``，并像无法确定的替代文本一样保留在 AST 转储中。
    """
    if len(node.args) >= 2:
        return node.args[1]
    for keyword in node.keywords:
        if keyword.arg == "alt":
            return keyword.value
    return None


def _blank_alts(code: str) -> tuple[ast.Module, list[_AltText]] | None:
    """（将每条替代文本的文字部分消去后解析得到的 *code*，按源顺序排列的替代文本）。

    *code* 无法解析时返回 None。置空发生在语法树上，而非源文本上：
    f-string 中的文字片段与隐式拼接中带引号的部分，是同一参数中的同类 AST 节点，
    只有源文本能区分它们。直接在文本上用占位符覆盖任一种形式，都需要猜测；
    猜错就会产生无法解析的源码，例如 ``show_plotly_with_alt(fig, <alt> f"...")``，
    使整个例外无法用于该 Notebook。设置常量的值可绕开这一问题，而且正是调用者所需：
    最终转储和比较的是语法树。

    两种替代文本都会置空，区别在于返回什么。普通字面量返回其文本，
    调用者可以要求输出完整、精确地保留它。计算生成的替代文本则按顺序返回文字片段，
    因为无法仅凭源代码知道呈现后的文本；调用者只能要求这些片段仍按顺序出现在输出内容中。

    置空计算生成的替代文本，正是此次改动的目的。根据计算值编写替代文本是正确做法，
    它能防止描述偏离图表，多次推送审查也要求这样做。若将这些片段留在比较用的转储中，
    修正 `case_studies/fx_pairs/06_linear` 或 `cme_futures/07_gbm` 的措辞就需要完整重新执行；
    而旁边普通字面量替代文本的同类修正却可作为差异接受。这与设立例外的目的恰好相反，
    且偏偏影响了那些依据数据框解读图表的 Notebook。

    不属于这两种形式的替代文本，例如变量，报告为 ``None``，并在语法树中保持不变，
    因此任何改动都会被当作普通源码漂移捕获。报告而非丢弃它，
    是因为丢弃会使后续每个位置都与输出携带的替代文本错位。
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    found: list[tuple[tuple[int, int], _AltText]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _alt_call_name(node.func) in ALT_FUNCS):
            continue
        arg = _alt_argument(node)
        if arg is None:
            continue
        position = (arg.lineno, arg.col_offset)
        parts = _alt_literal_spans(arg)
        if parts is None:
            found.append((position, None))
            continue
        alt: _AltText = (
            parts[0].value if isinstance(arg, ast.Constant) else tuple(c.value for c in parts)
        )
        for const in parts:
            const.value = "<alt>"
        found.append((position, alt))
    # ast.walk 按广度优先遍历，而非源代码顺序；与之比较的输出却按源代码顺序排列。
    found.sort(key=lambda item: item[0])
    return tree, [alt for _, alt in found]


def _semicolon_flags(code: str, tree: ast.Module) -> tuple[bool, ...]:
    """按源代码顺序，标明每个顶层语句是否以 ``;`` 结束。

    AST 看不到这一点，但它会改变输出：单元格最后一个表达式以分号结尾时，
    Jupyter 会抑制自动显示，因此 ``summary`` 和 ``summary;`` 产生相同 AST，却产生不同 Notebook。
    只有顶层语句重要，因为只有它们之中的最后一个会自动显示。
    """
    lines = code.encode("utf-8").splitlines()
    flags = []
    for stmt in tree.body:
        if stmt.end_lineno is None or stmt.end_col_offset is None:
            flags.append(False)
            continue
        line = lines[stmt.end_lineno - 1] if stmt.end_lineno - 1 < len(lines) else b""
        rest = line[stmt.end_col_offset :].split(b"#", 1)[0].strip()
        flags.append(rest.startswith(b";"))
    return tuple(flags)


_PAPERMILL_MARKER = re.compile(r"\s+papermill=\{.*\}(?=(?:\s+[A-Za-z_][A-Za-z0-9_-]*=)|\r?\n?$)")


def _comparable(
    src: str, *, strip_papermill: bool = False, blank_alts: bool = True
) -> list[tuple] | None:
    """将 *src* 的单元格缩减为替代文本编辑中保留不动的内容。

    对每个单元格，保留标记行与类型；对代码单元格，还保留替代文本置空后的 AST 转储和分号标记。
    AST 转储不含属性，因此更长的替代文本字符串或 ``ruff format`` 对调用重新换行都不会改变它；
    两者都属于排版，而排版不能改变输出。

    AST 会漏掉的内容则显式补回。标记行携带单元格标签，因此重新打标签算改动。
    单元格列表携带 ``# %%`` 边界，因此移动边界也算改动；它决定哪些代码共处一个单元格，
    从而决定单元格最后一个表达式。分号标记则记录自动显示是否被抑制。

    丢弃 Markdown 单元格正文：它在 ``.py`` 中属于注释，不影响输出，
    因此其文本可以自由修改，但标记和位置仍需计入。

    ``blank_alts=False`` 将替代文本字面量保留在转储中，适用于调用者判断漂移是否仅为*讲解文本*时。
    对 ``alt_text_only_drift`` 而言，置空是正确的，因为它同时检查输出是否已经带有新替代文本；
    不作这一检查的调用者会将修正后的替代文本当作讲解文本，
    继而保留仍含旧文字的输出元数据。
    """
    out: list[tuple] = []
    for marker, kind, body in _percent_cells(src):
        if strip_papermill:
            marker = _PAPERMILL_MARKER.sub("", marker)
        if kind != "code":
            # 仅在正文确实全为注释时处理。percent 格式的 Markdown 单元格没有其他内容，
            # 因此非注释行意味着标记与内容不符，丢弃正文会掩盖可执行代码。
            # 实测表明，在真实 Notebook 的最后一个 `# %% [markdown]` 标记后追加 `fig;`，
            # 直到此处开始比较正文之前，都会被放过。
            if all(not ln.strip() or ln.lstrip().startswith("#") for ln in body.splitlines()):
                out.append((marker, kind))
            else:
                out.append((marker, kind, body))
            continue
        if blank_alts:
            blanked = _blank_alts(body)
            if blanked is None:
                return None
            tree = blanked[0]
        else:
            try:
                tree = ast.parse(body)
            except SyntaxError:
                return None
        # 分号标记读取原始正文：现在置空只改变常量的值，
        # 因此语法树中的每个位置仍描述其来源文本。
        out.append((marker, kind, ast.dump(tree), _semicolon_flags(body, tree)))
    return out


def alt_text_only_drift(stamped_blob: str, py: Path, nb: dict) -> bool:
    """是否已证明源文件漂移不会改变执行输出。

    来源记录保存被执行的 ``.py`` blob，而任何 ``.py`` 编辑都会改变 blob，
    因此检查会将修正图表描述视为 Notebook 需要重新执行。对替代文本而言，这一答复错误且昂贵：
    ``show_plotly_with_alt`` 发布 ``metadata={..., "image/png": {"alt": alt}}``，
    图像本身却来自 ``fig._repr_mimebundle_()``，后者从不读取替代文本字符串。
    因此，Notebook 输出元数据中的替代文本是源字面量的原样副本，重新执行来修改它不会产生不同输出。
    ``nasdaq100_microstructure/04`` 需要耗费 90 分钟和 43 GB，只为重述四句话。

    当两个配对文件都已声明 ``cell_metadata_filter: tags,-all`` 时，
    移除行内 Papermill 执行元数据也会保留输出。Papermill 将计时和状态写入单元格标记，
    Jupyter 不执行这些值；精确的过滤设置可防止它们在下次同步时重新出现。

    以下两方面必须同时成立，两者都不是主观判断：

    * 每个单元格都对齐，标记、类型和顺序相同；替代文本字面量置空后，
      每个代码单元格的源代码逐字节相同，因此执行内容没有变化。
      只有 Markdown 正文不受限制，因为它们在 ``.py`` 中属于注释；并且
    * Notebook 输出元数据中的每条替代文本，已等于其自身单元格中的字面量，
      因此磁盘输出就是本源文件产生的输出。对 f-string 构造的替代文本，
      无法从源代码确定呈现后的文本，因此改为要求源文字仍按顺序出现在已有替代文本中，
      插值结果位于片段间隙。约定相同，只在必要处放宽。

    其他情况——常量改变、调用重排、末尾分号变化、``# %%`` 移动，
    或输出未携带对应替代文本——都属于过时，这正是来源记录要识别的情况。
    """
    old = subprocess.run(
        ["git", "cat-file", "blob", stamped_blob],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if old.returncode != 0:
        return False  # 来源记录指定的 blob 不在本仓库中，无法比较
    new_source = py.read_text(encoding="utf-8")
    filter_value = (nb.get("metadata", {}).get("jupytext", {}) or {}).get("cell_metadata_filter")
    cleaned_papermill = (
        "papermill={" in old.stdout
        and "papermill={" not in new_source
        and "cell_metadata_filter: tags,-all" in new_source
        and filter_value == "tags,-all"
    )
    old_cells = _comparable(old.stdout, strip_papermill=cleaned_papermill)
    new_cells = _comparable(new_source)
    if old_cells is None or new_cells is None or old_cells != new_cells:
        return False

    # 要求输出包含的替代文本来自新的 .py，而非 Notebook 自身的单元格源码。
    # 若从 Notebook 读取，比较的只是执行源码与同次执行产生的输出；每份已执行 Notebook 都满足这一点，
    # 却完全没有涉及真正要裁定的编辑。2026-09-08 实测：在 cme_futures/03_financial_features.py
    # 的普通字面量替代文本中追加一句，会被报告为 ALT-TEXT ONLY 并放行，输出元数据却仍保留旧句子，
    # 这恰好就是上段所说的过时状态。本函数前半部分已确认替代文本置空后，两份源文件的代码单元格
    # 相同且顺序一致，因此可以安全地按顺序配对。
    new_code_bodies = _code_bodies(new_source)
    nb_code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    alt_bearing = [
        c for c in nb_code_cells if any(fn in "".join(c.get("source", [])) for fn in ALT_FUNCS)
    ]
    # 只有带替代文本的 Notebook 才需要将两者对齐。没有替代文本调用时，本部分无须检查，
    # 若仍要求计数匹配，就会拒绝本函数同样支持的 Papermill 清理和纯 Markdown 修改。
    if alt_bearing and len(new_code_bodies) != len(nb_code_cells):
        return False
    for cell, new_body in zip(nb_code_cells, new_code_bodies, strict=False):
        src = "".join(cell.get("source", []))
        if not any(fn in src for fn in ALT_FUNCS):
            continue
        blanked = _blank_alts(new_body)
        if blanked is None:
            return False
        carried = [
            (out.get("metadata") or {}).get("image/png", {}).get("alt")
            for out in cell.get("outputs", [])
            if "image/png" in out.get("data", {})
        ]
        if len(blanked[1]) != len(carried):
            return False
        for a, c in zip(blanked[1], carried, strict=True):
            if a is None:
                # 此处无法读取的替代文本，例如变量。其完整范围保留在前半部分比较的 AST 转储中，
                # 因此任何编辑已会被判为过时；还需检查的只是输出是否带有替代文本，
                # 从而捕捉 Notebook 执行后新增的替代文本调用。
                if not c:
                    return False
            elif isinstance(a, tuple):
                if not _carries_prose(a, c):
                    return False
            elif a != c:
                return False
    return True


def _carries_prose(segments: tuple[str, ...], carried: str | None) -> bool:
    """*carried* 是否为带有这些文字 *segments* 的 f-string 的呈现结果。

    无法从源代码知道计算生成的替代文本最终显示为何，因此不能像普通字面量那样精确比较。
    可以要求的是：源文字仍按顺序出现在输出中，插值结果位于间隙；
    当 Notebook 输出由本源文件生成，或已修正为与本源文件一致时，此条件恰好成立。

    这与普通字面量分支采用的约定相同：只有输出元数据也带有修正，
    替代文本修正才可作为差异接受。编辑 ``.py`` 却让已执行的替代文本仍说旧内容，
    就是过时，也应被如此判定。
    """
    if carried is None:
        return False
    position = 0
    for segment in segments:
        found = carried.find(segment, position)
        if found < 0:
            return False
        position = found + len(segment)
    return True


def contradicts_injected_cell(nb: dict, parameters: dict[str, object]) -> str | None:
    """``parameters`` 与 Notebook 的注入单元格不一致的原因，或 None。

    仅当 Notebook 仍有 ``injected-parameters`` 单元格时有意义。
    没有该单元格，意味着两个方向上都没有证据，而非一致。
    """
    injected = injected_parameters(nb)
    if injected is None:
        return None
    declared_n = _normalize_parameters(parameters)
    injected_n = _normalize_parameters(injected)
    if declared_n == injected_n:
        return None
    return (
        f"declared parameters {parameters!r} do not match the injected-parameters "
        f"cell this notebook was executed with, {injected!r}"
    )


def unwritten_run(nb: dict, py: Path) -> str | None:
    """此来源记录为何会记录一次从未重写 Notebook 的运行；否则返回 None。

    摘要根据写入来源记录时文件中的现有内容计算。因此，运行若未写入就退出，
    就会把上次运行的输出留下，并将其记录为新输出，后续每项检查也都会自洽。
    这正是引入输出摘要的动因；只有此处的拒绝能捕获它，因为之后再无任何不一致可供检测。

    信号是源文件改变，却没有对应的输出变化：上一份来源记录说明 Notebook 从另一份 ``.py`` 执行，
    而输出与旧运行产生的输出逐字节相同。在 ``nohup ... &`` 下运行
    ``nbconvert --execute --inplace`` 会以状态码 0 退出，并恰好留下这种状态。

    没有先前来源记录可比较，或 ``.py`` 未变化时，不报告此问题。
    对未改变的源代码重新运行并得到相同数值，是正常操作，不能据此判断文件是否被写入。
    """
    previous = nb.get("metadata", {}).get(STAMP_KEY) or {}
    recorded = previous.get("outputs_digest")
    if recorded is None:
        return None
    if previous.get("source_py_blob") == git_blob(py):
        return None
    if recorded != outputs_digest(nb):
        return None
    return (
        "the .py has changed since the last stamp, but the outputs are exactly the "
        "ones the previous run produced. A run that changed the source and changed "
        "no output almost always means the execution never wrote this file - "
        "`nbconvert --execute --inplace` in the background exits 0 and does that. "
        "Re-execute and check the outputs moved. If this notebook really is "
        "deterministic enough that the change altered nothing it prints, pass "
        "--allow-unchanged-outputs to say so."
    )


def display_path(path: Path) -> Path:
    """在消息中如何称呼一个可能位于仓库之外的 Notebook。

    对 ``REPO_ROOT`` 之外的路径调用 ``relative_to`` 会报错，
    而此处每次使用它都在消息中，其中三处甚至在*拒绝消息*里。
    因此，最需要获知问题的调用者，反而从错误处理路径得到 ``ValueError`` 回溯，而非原本的错误。
    ``clear`` 已为此设置了局部 ``try``/``except``，这证明它确实发生过，而非只是在讨论可能性。

    只要 Notebook 在工作树外执行，就会发生这种情况：临时副本、``/tmp`` 下的暂存路径，
    或未来运行器写到其他地方的任何文件。
    """
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path


def stamp_notebook(
    nb_path: Path,
    executor: str,
    notes: str | None = None,
    *,
    parameters: dict[str, object],
    allow_unchanged_outputs: bool = False,
) -> dict:
    """记录本 Notebook 的执行方式。

    ``parameters`` 是执行者对本次运行所用覆盖参数的声明，生产运行使用 ``{}``。
    绝不从 Notebook 中反读该值；为何 ``metadata.papermill.parameters`` 无法回答此问题，见模块文档字符串。
    写入来源记录时会用声明的参数集覆盖该元数据，使旧残留无法继续存在并与来源记录矛盾。
    """
    py = paired_py(nb_path)
    if py is None:
        raise SystemExit(f"no paired .py for {display_path(nb_path)} — cannot stamp")
    # 在任何地方读取输出之前先移除，使下方摘要描述提交时的文件。每次新运行都会写回 Plotly 载荷，
    # 在此处理可避免顺序陷阱：先写来源记录再移除，会留下针对已不存在输出计算的摘要，
    # 让从未改变数值的 Notebook 被报告为 OUTPUTS CHANGED。操作无损且有明确范围：
    # 只移除已有静态图像副本的载荷，不触及源码、执行计数或其他 MIME 类型；
    # 若载荷是图表唯一副本，则跳过该输出。参见 strip_plotly_json.py。
    raw = nb_path.read_text(encoding="utf-8")
    stripped_raw, stripped_count, _ = _plotly_rewrite_counted(raw)
    if stripped_count:
        nb_path.write_text(stripped_raw, encoding="utf-8")
        raw = stripped_raw
    nb = json.loads(raw)
    conflict = contradicts_injected_cell(nb, parameters)
    if conflict:
        raise SystemExit(f"refusing to stamp {display_path(nb_path)}: {conflict}")
    if not was_executed(nb):
        # 检查会在提交时将此情况标为 HOLLOW；在这里捕捉，可在运行仍显示在屏幕上时指出出错步骤。
        # 原因是运行之后、写入来源记录之前执行 `jupytext --sync`，
        # 它从较新的 .py 重建 .ipynb，丢弃输出；nb-run.sh 正是为此将同步排在写入来源记录之后。
        raise SystemExit(
            f"refusing to stamp {display_path(nb_path)}: no code cell carries an "
            "output or an execution count, so nothing in it was executed. A stamp on this "
            "would claim a run that left no trace. Execute it, or leave it cleared."
        )
    if not allow_unchanged_outputs and (reason := unwritten_run(nb, py)):
        raise SystemExit(f"refusing to stamp {display_path(nb_path)}: {reason}")
    stamp = {
        "source_py_blob": git_blob(py, write=True),
        # 运行产生的内容，以及产生它的仓库代码。source_py_blob 两者都不覆盖；
        # 两者也都曾让被替代的结果在所有检查通过时进入 main：未改动 .py 下较早运行的输出，
        # 以及由此后已改变的 case_studies/utils 模块计算的输出。参见 outputs_digest 和 library_digest。
        "outputs_digest": outputs_digest(nb),
        "library_digest": library_digest(py),
        "executed_at": datetime.now(UTC).isoformat(),
        "executor": executor,
        "production": production_parameters(parameters),
        "parameters": parameters,
    }
    if notes:
        stamp["notes"] = notes
    metadata = nb.setdefault("metadata", {})
    metadata[STAMP_KEY] = stamp
    metadata.setdefault("papermill", {})["parameters"] = parameters
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp


def stamped_at(ref: str = "HEAD") -> set[str]:
    """在 *ref* 处已提交版本带有来源记录的 Notebook，使用仓库相对路径。

    对目录树执行一次 `git grep`，而非逐个读取 Notebook，
    因为每份没有来源记录的文件都需要这个答案，而这样的文件有数百份。
    """
    result = subprocess.run(
        ["git", "grep", "-l", f'"{STAMP_KEY}"', ref, "--", "*.ipynb"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    prefix = f"{ref}:"
    return {line[len(prefix) :] for line in result.stdout.splitlines() if line.startswith(prefix)}


def stamp_reference(base_branch: str = "main") -> str:
    """来源记录自此提交以来不得消失。

    不使用 ``HEAD``。将工作树与 ``HEAD`` 比较，只能发现尚未提交的移除，除此之外什么也看不到：
    一旦提交，两侧都没有来源记录，检查就会恰好在最需要它的地方保持沉默，
    也就是 CI 读取已推送分支时。从基准分支的分叉点比较，回答的才是“本分支是否移除了来源记录”，
    而且在 pre-commit 钩子、CI 和几天之后都会得到一致答案。

    没有可供分叉的基准分支时回退到 ``HEAD``，例如没有远程仓库的新克隆，
    或直接在 ``main`` 上工作，此时分叉点本来就是 ``HEAD``。
    """
    for ref in (f"origin/{base_branch}", base_branch):
        merge_base = subprocess.run(
            ["git", "merge-base", "HEAD", ref],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if merge_base.returncode == 0 and merge_base.stdout.strip():
            return merge_base.stdout.strip()
    return "HEAD"


def _fork_point(ref: str) -> str:
    """HEAD 从 *ref* 分叉的位置，用于 ``--since`` 下比较来源记录是否被移除。

    ``stamp_reference`` 对默认基准分支回答此问题。拉取请求会指定自己的基准，
    因此必须对该引用而非 ``origin/main`` 提出同一问题；否则，面向发布分支的 PR
    会把来源记录与一个两侧都不从其派生的提交比较。
    两者没有共同历史时，回退到 *ref* 本身，这是对无关引用的如实处理。
    """
    merge_base = subprocess.run(
        ["git", "merge-base", "HEAD", ref],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return merge_base.stdout.strip() if merge_base.returncode == 0 else ref


def was_executed(nb: dict) -> bool:
    """*nb* 中任意非空代码单元格显示已运行的证据时，返回 True。

    证据是输出或非 null 的 ``execution_count``。仅检查输出不够：
    只赋值、写文件或向其他位置记录日志的单元格，可以成功运行而不显示任何内容；
    完全由这些单元格组成的 Notebook 否则就会被视为从未执行。
    内核在每次执行时写入计数，只有显式操作才会清除它，因此两者结合可以区分“运行了但输出很少”与“未运行”。

    下方有两处需要此区分：CLEARED Notebook 没有执行证据，因此不作任何运行声明；
    STAMPED Notebook 则声称有一次完全未留下证据的生产运行，而真实运行不会如此。
    """
    saw_code = False
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        if not "".join(cell.get("source") or []).strip():
            continue
        saw_code = True
        if cell.get("outputs") or cell.get("execution_count") is not None:
            return True
    return not saw_code


def is_cleared(nb_path: Path) -> bool:
    """*nb_path* 既没有来源记录，也没有任何输出时，返回 True。

    编辑后尚未执行的 Notebook 以此状态提交；它也是使工作流成为线性流程的状态：
    编辑 ``.py``、同步、清空 ``.ipynb``、提交。此时 Notebook 不对任何运行作出断言，
    因而不存在让检查捕捉的虚假运行声明。执行后恢复输出和来源记录，检查也恢复核验它们。

    它与本检查要拒绝的空壳呈现结果可以精确区分：后者在空输出集合上带有 ``production: True``，
    声称发生了一次实际并不存在的运行；已清空的 Notebook 则完全没有来源记录。
    """
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return not nb.get("metadata", {}).get(STAMP_KEY) and not was_executed(nb)


def destamped(ref: str | None = None, only: set[str] | None = None) -> list[str]:
    """在 *ref* 时带有来源记录、当前却没有的 Notebook。

    ``only`` 将结果限定到指定路径，使 pre-commit 检查报告本提交移除的来源记录，
    而非其他提交先前已移除的记录。

    检查有意不判断从未带有来源记录的 Notebook：随着 Notebook 重运行，语料正逐步补上记录；
    若拒绝尚未补上的文件，就会让数百份无关的教学 Notebook 失败。
    但这留下一个漏洞：移除来源记录会关闭该文件的检查，而非让它失败，
    这与因从未查看而通过的审查具有相同问题。来源记录只应增加，
    因此不论由什么移除，曾有记录而现在没有的 Notebook 都属于退步。
    """
    return sorted(
        rel
        for rel in stamped_at(ref or stamp_reference())
        if (only is None or rel in only)
        and (REPO_ROOT / rel).exists()
        and not json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
        .get("metadata", {})
        .get(STAMP_KEY)
        # 同时移除来源记录和输出，是文档规定的、在重新执行前提交已编辑 Notebook 的方式；
        # 此处要发现的退步，是只移除来源记录却保留输出。
        and not is_cleared(REPO_ROOT / rel)
    )


class CheckResult(NamedTuple):
    """检查结果，每类对应一份仓库相对路径的 Notebook 列表。

    使用 ``NamedTuple`` 而非 dataclass，因为调用者会迭代结果并按位置解包；
    “任何类别都不得包含 ``only`` 范围之外的 Notebook”就是通过循环遍历结果断言的。
    """

    stale: list[str]
    testmode: list[str]
    contradicted: list[str]
    unverified: list[str]
    alt_only: list[str]
    hollow: list[str]
    outputs_changed: list[str]
    library_drift: list[str]
    # 来源记录写于两个摘要字段引入之前，因此两者都无法检查。只报告数量，不判失败：
    # 此前的每份来源记录都缺少这两项，若据此判失败，就会让所有分支同时因各自并不存在的缺陷而变红。
    undigested: list[str]


def check_all(
    strict: bool = False,
    only: set[str] | None = None,
) -> CheckResult:
    """Return the gate's verdicts over the tracked notebooks.

    ``stale``, ``testmode``, ``contradicted``, ``hollow`` and ``outputs_changed``
    fail. ``alt_only``, ``library_drift`` and ``undigested`` are reported so that
    forgiving a drift is never silent: a notebook in one of those lists has
    something that no longer matches its stamp, and the reason it is allowed is
    printed rather than assumed.

    ``library_drift`` is deliberately not a failure yet. On the measurement in
    the change that added it, it would immediately block at least five notebooks
    across three case studies, and turning it into a hard failure is a separate
    decision from being able to see it at all.

    ``only`` restricts the scan to the notebooks whose ``.ipynb`` or paired ``.py``
    is in that set of repo-relative paths. The pre-commit gate passes the staged
    files, so a notebook someone else left dirty in the working tree no longer
    blocks an unrelated commit; nothing unstaged can reach main, so the narrower
    scan gives up no protection. CI calls it with no ``only`` and still scans the
    whole tree.
    """
    stale: list[str] = []
    testmode: list[str] = []
    contradicted: list[str] = []
    unverified: list[str] = []
    alt_only: list[str] = []
    hollow: list[str] = []
    outputs_changed: list[str] = []
    library_drift: list[str] = []
    undigested: list[str] = []
    for nb_path in iter_notebooks():
        rel = str(nb_path.relative_to(REPO_ROOT))
        py = paired_py(nb_path)
        if py is None:
            continue  # 未配对的 Notebook 没有可据以判断漂移的 .py
        if only is not None and rel not in only and str(py.relative_to(REPO_ROOT)) not in only:
            continue
        try:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        stamp = nb.get("metadata", {}).get(STAMP_KEY)
        if not stamp:
            unverified.append(rel)
            continue
        stamped_blob = stamp.get("source_py_blob")
        if stamped_blob != git_blob(py):
            if alt_text_only_drift(stamped_blob, py, nb):
                alt_only.append(rel)
            else:
                stale.append(rel)
        if not stamp.get("production", False):
            testmode.append(f"{rel} (params={stamp.get('parameters')})")
        conflict = contradicts_injected_cell(nb, stamp.get("parameters") or {})
        if conflict:
            contradicted.append(f"{rel} ({conflict})")
        if not was_executed(nb):
            hollow.append(rel)
        stamped_outputs = stamp.get("outputs_digest")
        stamped_library = stamp.get("library_digest")
        if stamped_outputs is None and stamped_library is None:
            undigested.append(rel)
        else:
            if stamped_outputs is not None and stamped_outputs != outputs_digest(nb):
                outputs_changed.append(rel)
            if stamped_library is not None and stamped_library != library_digest(py):
                library_drift.append(rel)
    return CheckResult(
        stale,
        testmode,
        contradicted,
        unverified,
        alt_only,
        hollow,
        outputs_changed,
        library_drift,
        undigested,
    )


def code_cells_only(comparable: list[tuple] | None) -> list[tuple] | None:
    """从 *comparable* 中移除纯 Markdown 单元格后的结果。

    Markdown 单元格在 ``.py`` 中是注释块，新增、删除、合并或重新打标签都不会改变代码单元格的计算。
    每个代码单元格都有自己的 ``# %%`` 标记，因此移除两者之间的 Markdown 单元格不会将它们合并；
    Markdown 自身也不产生可能因此失效的输出。

    若非代码单元格的正文并非全是注释，`_comparable` 会保留它，
    因为此时标记不符合实际内容，丢弃正文会掩盖可执行文本。
    这些条目为三元组，此处出于同样原因保留；只移除可以证明仅包含讲解文本的二元组形式。
    """
    if comparable is None:
        return None
    return [cell for cell in comparable if cell[1] == "code" or len(cell) != 2]


def drift_is_prose_only(stamped_blob: str, py: Path) -> bool:
    """被判为过时的漂移是否未改变任何代码单元格，因而可用 ``sync-prose`` 解决。

    检查比较整个文件的 blob，因此任何 ``.py`` 编辑都会被视为过时。这是正确的默认方式：
    一个哈希即可明确判定。但它也会让报告要求仅移动了段落的作者“重新运行”，
    而 ``us_equities_panel`` 的重运行要花 52 小时，只为移动一个标题。
    此判断并不豁免漂移：``.ipynb`` 仍带有旧讲解文本，仍需更新。
    它只决定报告应指出两种更新方式中的哪一种。

    与 ``sync_prose`` 自身的检查采用同一比较，因此这里判为仅讲解漂移的 Notebook，
    恰好只需一次 ``sync-prose`` 即可通过；判为可执行内容漂移的，则确实需要运行。
    """
    old = subprocess.run(
        ["git", "cat-file", "blob", stamped_blob],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if old.returncode != 0:
        return False  # 来源记录指定的 blob 已不存在，无法比较，因此不放宽报告
    before = code_cells_only(_comparable(old.stdout, blank_alts=False))
    after = code_cells_only(_comparable(py.read_text(encoding="utf-8"), blank_alts=False))
    return before is not None and after is not None and before == after


def drift_is_alt_and_prose_only(stamped_blob: str, py: Path) -> bool:
    """被判为过时的漂移是否仅限于讲解文本与替代文本字面量，因而可用 ``sync-alt`` 解决。

    ``drift_is_prose_only`` 比较时保留替代文本字面量，因此会将修正后的替代文本视为代码单元格变化，
    并报告“重新运行”。这既错误又昂贵：``sync-alt`` 会将修正后的字符串写入输出元数据，
    得到的字节恰好与重运行产生的相同，因为图像来自 ``fig._repr_mimebundle_()``，
    它从不读取替代文本字符串。

    两个分类器只差一个参数。将替代文本置空后再次比较，回答的是代码单元格中是否有
    替代文本字面量*以外*的内容变化。没有，就是 ``sync-alt`` 的适用情况；
    有，就落入本该所属的重新运行类别。

    两者都不限制 Markdown，因为都会丢弃纯 Markdown 单元格（`code_cells_only`）：
    新增、删除、合并或重新打标签，都不会改变代码单元格的计算。这一点在这里很关键，并非无关细节：
    让 Notebook 遵守结果单元格规则，本来就会新增 Markdown 单元格并重新打标签；
    与替代文本修正一次完成，正是本分类器要正确判定成本的情形。

    指出正确命令就是全部目的。``sync-alt`` 仍可能因本分类器看不到的原因拒绝 Notebook，
    例如替代文本通过变量传入，或无法从执行输出还原计算型替代文本的插值结果；
    拒绝时会明确说明。若报告直接说“重新运行”，就根本不会走到这一步。
    """
    old = subprocess.run(
        ["git", "cat-file", "blob", stamped_blob],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if old.returncode != 0:
        return False  # 来源记录指定的 blob 已不存在，无法比较，因此不放宽报告
    before = code_cells_only(_comparable(old.stdout, blank_alts=True))
    after = code_cells_only(_comparable(py.read_text(encoding="utf-8"), blank_alts=True))
    return before is not None and after is not None and before == after


def _import_bindings(body: str) -> dict[str, tuple[int, int]] | None:
    """*body* 中每个导入绑定的名称，映射到其语句所在的物理行范围。

    ``import a.b`` 绑定 ``a``；``import a.b as c`` 绑定 ``c``；``from x import y`` 绑定 ``y``。
    范围覆盖整个语句，而非别名，因为括号包围的导入块中任何位置的注释，
    都是作者对该块的说明；只要有这类注释，此处就拒绝。
    """
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return None
    out: dict[str, tuple[int, int]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        span = (node.lineno, node.end_lineno or node.lineno)
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            out[bound] = span
    return out


def _ends_in_an_expression(body: str) -> bool | None:
    """单元格主体的最后一个语句是否为 Jupyter 会显示的表达式。

    ``ast_node_interactivity`` 为 ``last_expr``，因此若最后一个语句是 ``ast.Expr``，
    单元格会显示其值；否则不显示。导入不是表达式，所以末尾的导入不显示任何内容，
    并抑制其前一个语句原本会显示的内容。

    最后一个语句为字面量 ``None`` 的单元格，在此会被视为显示内容，Jupyter 实际却不显示。
    这个方向只会增加拒绝，因此不另行处理，避免加入一个无法由测试检出的多余分支。
    """
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return None
    return bool(tree.body) and isinstance(tree.body[-1], ast.Expr)


def _unused_imports_removed(source: str) -> str | None:
    """移除 ruff 报告为 F401 的每个导入后的 *source*；ruff 无法给出判断时返回 None。

    用产生编辑的同一工具规范化两侧，才能使问题可判定，而非另写一套与 ruff 逐渐偏离的绑定分析。
    这也按构造直接提供了 ``# noqa: F401`` 的拒绝行为：ruff 不报告被抑制的导入，
    因此这类导入会在两侧都保留下来，删除它仍会被视为代码变化，仍需要运行。

    ``--isolated`` 有意忽略仓库的 ``pyproject.toml``，因为其中目前关闭了 ``F401``。
    若读取该配置，本函数就会原样返回输入，并静默将每次漂移都判为可执行内容变化。

    **前置条件检查 ruff 是否可导入，而非运行打印了什么。**退出码 1 可以表示“ruff 运行并报告了内容”，
    ``python -m <missing module>`` 也以 1 退出，因此仅凭退出码无法区分。
    ``test-unit`` 没有安装 ruff，本函数读回未改文件，两侧都规范化为自身，
    该处理层便不再起作用，却没有任何提示。最初的修复是检查 stderr，但这种修复可以失效，
    因为 ruff 成功运行时也会在那里写警告：退出码 0 时可能出现
    ``No Python files found under the given path(s)``，退出码 1 时也可能同时给出真实诊断与不兼容规则警告。
    在下方 argv 中两者都不会触发，但只差一个标志就会出现，失败又会是静默的那个方向。
    ``find_spec`` 回答了真正要问的问题，ruff 选择打印的任何消息都不会改变其答案。
    """
    if importlib.util.find_spec("ruff") is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cell_source.py"
        path.write_text(source, encoding="utf-8")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "ruff",
                "check",
                "--isolated",
                "--no-cache",
                "--select",
                "F401",
                "--fix",
                "--quiet",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode not in (0, 1):
            return None
        return path.read_text(encoding="utf-8")


def removed_import_bindings(old_src: str, new_src: str) -> list[str] | None:
    """若编辑只移除了绑定而无其他改动，返回这些绑定；否则返回 None。

    ``None`` 表示拒绝，涵盖源代码无法解析、单元格数量变化，
    以及被移除绑定的语句带有注释的情况。不需要为*新增*导入设置分支：
    规范化后仍存在的新增导入会改变所比较的 AST；若未保留，说明当前 ``.py`` 仍有未使用导入，
    ``drift_is_unused_import_only`` 会在到达这里之前拒绝它。

    注释规则扩展了 ``noqa`` 拒绝规则。本仓库用 ``# noqa: F401`` 标记虽然未被引用、
    却起关键作用的导入；上游处理按构造已覆盖它。不采用 ``noqa`` 写法的注释，
    也是同一作者用自己的话表达同类意思，因此也会拒绝。

    显示规则覆盖了另一种情况：移除导入不会改变计算，却会改变单元格输出。
    单元格以 ``frame``、``import json`` 依次结尾时不显示任何内容，因为导入是最后一个语句；
    删除导入后，``frame`` 变为最后一个语句，下次执行就会显示已提交 Notebook 中没有的表格。
    此层的每项比较都看不到这一点：两侧规范化为同一源代码，代码单元格 AST 一致，
    保留的输出计数又来自尚未重运行的 Notebook。因此直接比较两份原始源代码来检查，
    而且只在移除操作使表达式移到末尾时拒绝：若从末尾表达式前方删除导入，
    显示不变，就可以接受。
    """
    old_cells = _code_bodies(old_src)
    new_cells = _code_bodies(new_src)
    if len(old_cells) != len(new_cells):
        return None
    removed: list[str] = []
    for old_body, new_body in zip(old_cells, new_cells, strict=True):
        old_binds = _import_bindings(old_body)
        new_binds = _import_bindings(new_body)
        if old_binds is None or new_binds is None:
            return None
        # 已知两个正文都可解析；任一个不可解析时，上方 `_import_bindings` 已拒绝，
        # 因此此处两个调用都不会返回 None。仍按这种方式书写，使这一前提将来若改变，
        # 无法解析的旧正文会导致拒绝，而非被理解为“没有显示内容”。
        if _ends_in_an_expression(new_body) and not _ends_in_an_expression(old_body):
            return None
        old_lines = old_body.splitlines()
        for name in sorted(set(old_binds) - set(new_binds)):
            start, end = old_binds[name]
            if any("#" in line for line in old_lines[start - 1 : end]):
                return None
            removed.append(name)
    return removed


def drift_is_unused_import_only(stamped_blob: str, py: Path) -> tuple[bool, list[str]]:
    """被判为过时的漂移，是否只移除了未被任何代码单元格引用的导入。

    此前的三层处理按构造就是安全的。Markdown 单元格在 ``.py`` 中是注释块，不会改变代码计算；
    替代文本字面量作为 ``fig._repr_mimebundle_()`` 从不读取的元数据进入输出；
    清理后的路径则与清理器自身的输出逐字节比较。**本层的安全性基于假设，
    其假设是未被引用的导入没有副作用。**

    源代码无法区分这两类情况：依靠副作用发挥关键作用的导入，按构造就没有引用，
    因此看起来与无用导入完全相同。``case_studies/utils/latent_factors/__init__.py``
    为 cudart 符号顺序导入 ``torch``，却从未引用它，这正是此处看不到的形式。

    **还有第二种形式，直到造成一次 CI 失败才被记录：重新导出。**
    ``case_studies/utils/gbm.py`` 导入 ``fold_seed`` 却从不调用，
    因为 ``tests/test_fold_seed_coupling.py`` 会断言 ``gbm.fold_seed is fold_seed``。
    使用方通过模块对象读取名称，因此定义文件不再提及它，看起来与无用导入无法区分。
    它也会绕过显而易见的审查检查“没有文件仍引用自己丢失的名称”，
    因为引用在另一个文件中，写作 ``<module>.<name>``。手动清理导入时应搜索这种写法。

    本命令比这种全面搜索更窄，目前此形式无法到达它：它只编辑旁边有 ``.ipynb`` 的 ``.py``；
    2026-09-15 的实测表明，484 个配对文件没有一个是仓库内 ``import_module`` 调用的目标，
    因此没有代码将其中任何一个作为模块导入后读取属性。这是当前目录树的事实，而非保证：
    带编号的名称虽不是标识符，仍可通过 ``import_module`` 导入，
    ``data/`` 下已有一个未配对文件这样被导入。两项措施只能缩小问题，无法彻底消除它。
    ``# noqa: F401`` 及语句上的其他任何注释都会导致拒绝，这是源代码提供的唯一信号。
    此外，``sync_imports`` 会将每个被移除绑定写入来源记录，
    因此在此通过是一项带日期、后续读者可以核查的声明，而非沉默。

    **未引用导入发挥关键作用的第三种情况可以判定，因此会拒绝，而非假定不存在。**
    若导入是单元格的最后一个语句，它会抑制前一表达式的显示；删除它，会使下次执行
    显示已提交 Notebook 中没有的输出。``removed_import_bindings`` 比较两份原始源代码，
    并据此拒绝文件。这里其他检查都看不到这一点：两侧规范化为相同源代码，代码单元格 AST 一致，
    而保留输出计数，无论哪种情况都只是 Notebook 尚未重运行时的状态。

    返回判定结果和被移除的绑定，因为调用者两者都需要；分别计算两次，
    可能使报告与来源记录不一致。
    """
    old = subprocess.run(
        ["git", "cat-file", "blob", stamped_blob],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if old.returncode != 0:
        return False, []  # 来源记录指定的 blob 已不存在，无法比较，因此不放宽报告
    old_src = old.stdout
    new_src = py.read_text(encoding="utf-8")
    fixed_old = _unused_imports_removed(old_src)
    fixed_new = _unused_imports_removed(new_src)
    if fixed_old is None or fixed_new is None:
        return False, []
    if fixed_new != new_src:
        # .py 仍含有 ruff 会移除的未使用导入。拒绝它，才能让来源记录的声明保持精确：
        # “此源文件已没有剩余未使用导入”，也避免未完成的处理对同一 Notebook 两次使用此处理层。
        return False, []
    before = code_cells_only(_comparable(fixed_old, blank_alts=False))
    after = code_cells_only(_comparable(fixed_new, blank_alts=False))
    if before is None or after is None or before != after:
        return False, []
    removed = removed_import_bindings(old_src, new_src)
    if not removed:
        return False, []
    return True, removed


def _output_counts(nb: dict) -> list[int]:
    """按顺序返回每个代码单元格的输出数，这是讲解文本同步必须保持不变的单位。"""
    return [len(c.get("outputs", [])) for c in nb.get("cells", []) if c.get("cell_type") == "code"]


def sync_prose(nb_path: Path) -> str:
    """将仅涉及讲解文本的 ``.py`` 编辑合入已执行 Notebook，而不重新运行。

    来源记录保存被执行的 ``.py`` blob，因此任何 ``.py`` 编辑都会被视为过时。
    对讲解文本编辑，这是错误答复，也因此使按书面标准修正 Notebook 被认为成本难以承受：
    将四个段落合为一个，只是不会改变任何数值的 Markdown 修改；
    若要求重运行 `us_equities_panel`，代价就成了 52 小时。

    原地编辑 Markdown 单元格的*文本*，已经由 ``alt_text_only_drift`` 允许。
    未被允许的是改变讲解文本的*结构*，例如删除一个单元格、合并两个或新增一个；
    而这恰好是让 Notebook 遵守三个带标签单元格规则所必需的。因此检查比实际约束更严格。

    此命令并非绕过检查，而是让检查的声明重新成立。声明是“此 .ipynb 由此 .py 生成”，
    编辑讲解文本后，对每个进行计算的单元格，这仍然成立。因此：

    * 每个代码单元格必须与来源记录中的源文件精确匹配：标记、标签、AST、显示抑制和顺序均相同。
      其他任何情况都会被拒绝，Notebook 仍需进行本来就需要的重运行。
    * ``jupytext --update`` 将新讲解文本写入现有 ``.ipynb`` 并保留输出，
      而非重建文件并丢失输出。
    * 来源记录保留原始 ``executed_at`` 和 ``executor``，因为它们记录了 Notebook
      实际在何时、由什么执行。只更新 blob，并添加说明记录此次变化仅涉及讲解文本。
    """
    py = paired_py(nb_path)
    rel = nb_path.relative_to(REPO_ROOT)
    if py is None:
        raise SystemExit(f"no paired .py for {rel}")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = nb.get("metadata", {}).get(STAMP_KEY)
    if not stamp:
        raise SystemExit(
            f"{rel} carries no provenance stamp, so there is no executed state to preserve. Run it."
        )
    stamped_blob = stamp["source_py_blob"]
    old = subprocess.run(
        ["git", "cat-file", "blob", stamped_blob],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if old.returncode != 0:
        raise SystemExit(
            f"{rel} is stamped against blob {stamped_blob[:12]}, which is not in this repo, so "
            "the code cells cannot be compared. This is NOT a reason to re-run: it means the .py "
            "that was executed was never stored, which is the normal state for a run against an "
            "uncommitted working tree. Reconstruct that source, check it hashes to the sha above "
            "with `git hash-object <file>`, then `git hash-object -w <file>` to put it in the "
            "store. Stamps written from here on store the blob, so this cannot recur for them."
        )
    # 此处不置空替代文本字面量。本命令保留输出，因此若输出元数据没有新替代文本，
    # 就会在仍呈现旧文字时被标为最新。真正的替代文本修正由 `alt_text_only_drift` 判定，
    # 它检查输出已带有该修正，不会到达本命令。
    before = code_cells_only(_comparable(old.stdout, blank_alts=False))
    after = code_cells_only(_comparable(py.read_text(encoding="utf-8"), blank_alts=False))
    if before is None or after is None:
        raise SystemExit(f"{rel}: could not parse one of the two sources - refusing")
    if before == after:
        pass
    else:
        # 指出首个差异。只说“有内容变化”，会让作者重新查看两千行文件的完整差异，
        # 才能确定是否由自己的修改造成。
        where = next(
            (i for i, (a, b) in enumerate(zip(before, after)) if a != b),
            min(len(before), len(after)),
        )
        detail = f"code cell {where + 1} differs"
        if len(before) != len(after):
            detail = f"{len(before)} code cells in the executed source, {len(after)} now"
        raise SystemExit(
            f"{rel}: {detail}, so this is not a prose-only edit and the outputs on disk are "
            "not the ones this source produces. Re-run the notebook."
        )

    before_counts = _output_counts(nb)

    result = subprocess.run(
        [sys.executable, "-m", "jupytext", "--to", "ipynb", "--update", str(py)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        if "No module named jupytext" in result.stderr:
            raise SystemExit(
                f"{rel}: jupytext is not installed in {sys.executable}. Run this command through "
                "the repository environment with `uv run python`."
            )
        raise SystemExit(f"{rel}: jupytext --update failed:\n{result.stderr}")

    # 逐单元格检查，而非只看“Notebook 仍有一些输出”。只要一个代码单元格带有输出，
    # `was_executed` 就为 True，因此无法发现仅保留第一个单元格输出、丢弃其余输出的更新。
    # 这正是重要的失败形式，因为 Notebook 随后会被重新记录为完整执行，
    # 而其大部分内容呈现出来却为空白。
    after_counts = _output_counts(json.loads(nb_path.read_text(encoding="utf-8")))
    if after_counts != before_counts:
        lost = [i + 1 for i, (b, a) in enumerate(zip(before_counts, after_counts)) if a < b]
        raise SystemExit(
            f"{rel}: the update changed the outputs, which is the one thing it exists to "
            + (
                f"avoid - code cell(s) {lost} lost theirs. "
                if lost
                else f"avoid - {len(before_counts)} code cells before, {len(after_counts)} now. "
            )
            + "The file has been left as jupytext wrote it; restore it with `git checkout`."
        )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = dict(stamp)
    stamp["source_py_blob"] = git_blob(py, write=True)
    stamp["notes"] = (
        f"prose synced from the .py at {datetime.now(UTC).isoformat()} without re-executing; "
        f"every code cell is identical to blob {stamped_blob[:12]}"
    )
    nb.setdefault("metadata", {})[STAMP_KEY] = stamp
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp["source_py_blob"]


def sync_imports(nb_path: Path) -> str:
    """将移除未引用导入的改动合入已执行 Notebook，而不重新运行。

    ``sync_prose`` 拒绝这种改动是正确的：删除导入会改变代码单元格的 AST，
    因此 ``_comparable`` 报告单元格变化，报告要求重运行。规则 6 规定，
    不改变计算值的修复无须重运行，因此这一义务本已不存在；但检查仍拒绝提交，
    而规则 5 又规定绝不绕过钩子。没有本命令，一个含 734 个输出的 Notebook 中
    无用的 ``import numpy`` 就完全无法清理并合入。
    ``sync-prose``、``sync-alt`` 和 ``sync-paths`` 各自要填补的也是同类缺口。

    ruff 对两侧进行规范化，使此问题可判定。若从来源记录中的源文件和当前源文件
    分别移除所有未使用导入后，得到完全相同的两个代码单元格序列，就说明编辑没有移除其他内容。
    此判断依赖何种无法检查的假设，参见 ``drift_is_unused_import_only``。

    使用与 ``sync_prose`` 相同的机制保留输出，并用相同的逐单元格计数检查确保这一点。
    导入语句不产生输出，因此若移除后输出数发生变化，就说明还改变了其他内容。
    """
    py = paired_py(nb_path)
    rel = nb_path.relative_to(REPO_ROOT)
    if py is None:
        raise SystemExit(f"no paired .py for {rel}")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = nb.get("metadata", {}).get(STAMP_KEY)
    if not stamp:
        raise SystemExit(
            f"{rel} carries no provenance stamp, so there is no executed state to preserve. Run it."
        )
    stamped_blob = stamp["source_py_blob"]
    ok, removed = drift_is_unused_import_only(stamped_blob, py)
    if not ok:
        raise SystemExit(
            f"{rel}: this is not an unused-import removal. Either a code cell changed for some "
            "other reason, or an import was added, or a removed import carried a comment - "
            "`# noqa: F401` marks an import that is load-bearing while unreferenced, and this "
            "command will not delete the evidence that it was. Re-run the notebook, or use "
            "sync-prose for a markdown-only edit."
        )

    before_counts = _output_counts(nb)
    result = subprocess.run(
        [sys.executable, "-m", "jupytext", "--to", "ipynb", "--update", str(py)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        if "No module named jupytext" in result.stderr:
            raise SystemExit(
                f"{rel}: jupytext is not installed in {sys.executable}. Run this command through "
                "the repository environment with `uv run python`."
            )
        raise SystemExit(f"{rel}: jupytext --update failed:\n{result.stderr}")

    after_counts = _output_counts(json.loads(nb_path.read_text(encoding="utf-8")))
    if after_counts != before_counts:
        lost = [i + 1 for i, (b, a) in enumerate(zip(before_counts, after_counts)) if a < b]
        raise SystemExit(
            f"{rel}: the update changed the outputs, which is the one thing it exists to "
            + (
                f"avoid - code cell(s) {lost} lost theirs. "
                if lost
                else f"avoid - {len(before_counts)} code cells before, {len(after_counts)} now. "
            )
            + "The file has been left as jupytext wrote it; restore it with `git checkout`."
        )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = dict(stamp)
    stamp["source_py_blob"] = git_blob(py, write=True)
    # 指明每个绑定。这是唯一说明具体移除了哪些导入的记录；
    # 分类器会将通过副作用发挥关键作用的导入视为无用，这是其盲点。
    # 只有记下名称，后续读者才有可能核查这一点。
    stamp["notes"] = (
        f"unreferenced imports removed from the .py at {datetime.now(UTC).isoformat()} without "
        f"re-executing: {', '.join(removed)}. Every other code cell is identical to blob "
        f"{stamped_blob[:12]}; no output was rewritten."
    )
    nb.setdefault("metadata", {})[STAMP_KEY] = stamp
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp["source_py_blob"]


def sync_inert(nb_path: Path, reason: str) -> str:
    """合入不会改变已执行运行所计算内容的代码编辑，而不重新运行。

    这是 ``sync-*`` 系列的最后手段，也是唯一无法仅凭源代码判定的方式。
    ``sync-prose``、``sync-alt``、``sync-paths`` 和 ``sync-imports`` 各自机械识别对应编辑，
    并拒绝其他改动。有些不影响计算的编辑无法这样识别：例如，从一个已被该次运行参数保证成立的
    保护条件中移除一个合取项，或传递一个不进入任何已存储身份的参数。
    规则 6 规定此类修复无须重运行；若 Notebook 所属案例研究已冻结模型总体，
    重运行不只是昂贵，冻结规则还会拒绝它，因此否则只能发布无输出的 Notebook，或完全不修复。

    除“不影响计算”这一声明本身外，其他内容都以机械方式检查。
    磁盘输出必须仍与已记录运行产生的输出逐字节相同，因此经过编辑、重新呈现或手写的输出
    都不能通过本命令进入；``.py`` 必须确实有变化；``.ipynb`` 源内容则由 ``.py`` 重建，
    使配对文件不能不一致。

    不检查的是为何编辑不影响计算，因此 ``reason`` 必填，并写入来源记录。
    保留 ``executed_at``、``executor``、``parameters`` 和 ``outputs_digest``：
    输出仍属于那次运行，伪造执行时间反而会成为记录中日后无人能够纠正的部分。
    """
    py = paired_py(nb_path)
    rel = nb_path.relative_to(REPO_ROOT)
    if py is None:
        raise SystemExit(f"no paired .py for {rel}")
    if len(reason.split()) < 5:
        raise SystemExit(
            f"{rel}: --reason must say why the edit cannot change what the run computed. "
            "It is the only record of an assertion this command cannot check."
        )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = nb.get("metadata", {}).get(STAMP_KEY)
    if not stamp:
        raise SystemExit(
            f"{rel} carries no provenance stamp, so there is no executed state to preserve. Run it."
        )
    recorded = stamp.get("outputs_digest")
    if recorded is None:
        raise SystemExit(
            f"{rel}: the stamp records no outputs_digest, so nothing pins its outputs."
        )
    if recorded != outputs_digest(nb):
        raise SystemExit(
            f"{rel}: the outputs on disk are not the ones the stamp records, so this is not an "
            "edit that left the run's results alone. Re-run the notebook, or use the sync-* "
            "command that matches what actually changed."
        )
    stamped_blob = stamp["source_py_blob"]
    if stamped_blob == git_blob(py):
        raise SystemExit(
            f"{rel}: the .py has not moved since the stamp, so there is nothing to fold in."
        )

    before_counts = _output_counts(nb)
    result = subprocess.run(
        [sys.executable, "-m", "jupytext", "--to", "ipynb", "--update", str(py)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        if "No module named jupytext" in result.stderr:
            raise SystemExit(
                f"{rel}: jupytext is not installed in {sys.executable}. Run this command through "
                "the repository environment with `uv run python`."
            )
        raise SystemExit(f"{rel}: jupytext --update failed:\n{result.stderr}")

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    if _output_counts(nb) != before_counts:
        raise SystemExit(
            f"{rel}: the update changed the outputs, which is the one thing it exists to avoid. "
            "The file has been left as jupytext wrote it; restore it with `git checkout`."
        )
    if outputs_digest(nb) != recorded:
        raise SystemExit(
            f"{rel}: the update changed outputs_digest, so the .py and the executed notebook "
            "disagree about more than the source. Restore it with `git checkout`."
        )

    stamp = dict(stamp)
    previous_library = stamp.get("library_digest")
    stamp["source_py_blob"] = git_blob(py, write=True)
    stamp["library_digest"] = library_digest(py)
    stamp["inert_edit"] = {
        "reason": reason,
        "folded_at": datetime.now(UTC).isoformat(),
        "previous_source_py_blob": stamped_blob,
        "previous_library_digest": previous_library,
    }
    nb.setdefault("metadata", {})[STAMP_KEY] = stamp
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp["source_py_blob"]


def sync_paths(nb_path: Path) -> str:
    """为唯一改动是路径清理器改写的 Notebook 更新来源记录。

    `sanitize_notebook_paths.py` 会改写单元格输出中的机器专属路径，
    输出路径又被 `outputs_digest` 哈希，因此清理会被视为过时。现有处理层都不覆盖它：
    `sync-prose` 因输出变化而拒绝，`sync-alt` 写入的是替代文本，而图表标题属于代码变化。

    此处要求重运行不只是昂贵，更是错误。重新执行无法从输出中移除工作树路径，
    只会改为写入*当前*工作树路径，因此检查等于要求执行重新引入缺陷的那一步。
    `VOLATILE_OUTPUT_KEYS` 对图表 `alt` 采用的也是同样理由：重新执行同样不能改变图像。

    按可判定规则核验，而非依赖信任。本命令不接受“作者说只改了路径”。
    它读取已提交的 Notebook，对其应用清理器，并要求结果与磁盘文件精确相同。
    数值改变、单元格被编辑、图表重新生成等其他任何情况，都无法通过比较而会被拒绝。
    来源记录保留 `source_py_blob`、`executed_at` 和 `executor`，
    因为 `.py` 未改动，输出仍是那次运行产生的结果。
    """
    return _fold_output_rewrite(
        nb_path,
        rewrite=_sanitize_rewrite,
        what="paths sanitized",
        note="machine-specific paths sanitized out of the outputs",
    )


def _sanitize_rewrite(raw: str) -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sanitize_notebook_paths import sanitize_notebook

    return sanitize_notebook(raw)[0]


def _plotly_rewrite(raw: str) -> str:
    return _plotly_rewrite_counted(raw)[0]


def _plotly_rewrite_counted(raw: str) -> tuple[str, int, int]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from strip_plotly_json import strip_plotly

    return strip_plotly(raw)


def sync_plotly(nb_path: Path) -> str:
    """为唯一改动是移除 Plotly JSON 的 Notebook 更新来源记录。

    `strip_plotly_json.py` 会从已经带有同一图表静态 `image/png` 的输出中，
    移除嵌入的 `application/vnd.plotly.v1+json` 载荷。
    该载荷被 `outputs_digest` 哈希，因此移除会被视为过时。

    要求重运行是错误的，理由与路径清理后相同：重新执行会立即写回 Plotly JSON，
    因此检查等于要求执行撤销修复的那一步。读者所见内容不变：
    移除操作依赖的 PNG 正是每个静态阅读器原本显示的图表；没有 PNG 的输出会被拒绝处理。

    与 `sync_paths` 一样，按可判定规则核验而非依赖信任：
    对已提交 Notebook 重新执行移除操作，结果必须与磁盘文件逐字节相同。
    """
    return _fold_output_rewrite(
        nb_path,
        rewrite=_plotly_rewrite,
        what="Plotly JSON stripped",
        note="embedded Plotly figure JSON stripped from outputs carrying a static image",
    )


def _fold_output_rewrite(
    nb_path: Path,
    *,
    rewrite: Callable[[str], str],
    what: str,
    note: str,
) -> str:
    """将对 Notebook 输出可机械重现的改写合入其来源记录。

    由 `sync_paths` 和 `sync_plotly` 共用，两者只在改写方式和措辞上不同。
    这两种编辑都无法通过重新执行产生，重新执行反而会撤销它们，
    因此来源记录保留 `source_py_blob`、`executed_at` 和 `executor`，仅更新 `outputs_digest`。

    此处不凭作者陈述判断改了什么。它对 HEAD 中已提交的 Notebook 再次应用 *rewrite*，
    要求结果与工作副本精确相同。数值改变、单元格编辑或图表重新生成都会使比较失败并被拒绝，
    因为此处无法区分这些情况。
    """
    rel = nb_path.relative_to(REPO_ROOT)

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = nb.get("metadata", {}).get(STAMP_KEY)
    if not stamp:
        raise SystemExit(
            f"{rel} carries no provenance stamp, so there is no executed state to preserve."
        )

    # 已经合入。中途停止的批处理必须可以恢复；若不处理此情况，
    # 第二轮就会拒绝第一轮已完成的每份 Notebook，因为磁盘来源记录理应已不同于 HEAD，
    # 而下方检查恰好拒绝这种差异。
    if stamp.get("outputs_digest") == outputs_digest(nb):
        return stamp["outputs_digest"]

    committed = subprocess.run(
        ["git", "show", f"HEAD:{rel}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if committed.returncode != 0:
        raise SystemExit(
            f"{rel} is not committed at HEAD, so there is nothing to compare the rewrite "
            "against. This command folds in a rewrite of an already-committed notebook."
        )

    old = json.loads(committed.stdout)
    old_stamp = old.get("metadata", {}).get(STAMP_KEY) or {}

    # 在 `outputs_digest` 引入前写入的来源记录，没有任何信息固定其输出。
    # 检查明确说明这一点，只统计此类 Notebook，而不判失败。因此，此次改写不会使任何此类信息失效，
    # 也没有需要重新记录的内容。在此写入摘要，就会断言这些输出正是那次运行产生的输出，
    # 而字段缺失恰好意味着无人可以作出这一声明。
    #
    # 没有此分支，下方比较会得到 `<digest> != None`，并以“改写前就已过时”为由拒绝 Notebook。
    # 这是错误的：它是未注明日期，而非过时。`18_transaction_costs` 和 `19_risk_management`
    # 中有六份 Notebook 处于此状态，`sync_paths` 也一直以同样方式拒绝它们。
    # 必须在任何来源记录比较前运行：这是唯一确认工作副本只包含此次改写、没有其他改动的检查。
    # 下方每个分支都依赖这一点，包括完全不写来源记录的分支。
    if json.loads(rewrite(committed.stdout)) != nb:
        raise SystemExit(
            f"{rel}: the file on disk is not the committed notebook with {what}, so something "
            "else changed too. Refusing - this command cannot tell a moved number from a "
            "mechanical rewrite, so it insists the two agree exactly."
        )

    if old_stamp.get("outputs_digest") is None:
        return ""

    if old_stamp.get("outputs_digest") != stamp.get("outputs_digest"):
        raise SystemExit(
            f"{rel}: the stamp on disk is not the one at HEAD, so this working copy carries "
            "more than the rewrite. Refusing rather than stamping over it."
        )
    if outputs_digest(old) != old_stamp.get("outputs_digest"):
        raise SystemExit(
            f"{rel}: the committed notebook's outputs already disagree with its own stamp, so "
            "it was stale before this rewrite. That is a re-run, not a mechanical edit."
        )

    stamp = dict(stamp)
    stamp["outputs_digest"] = outputs_digest(nb)
    stamp["notes"] = (
        f"{note} at {datetime.now(UTC).isoformat()} without re-executing; every other "
        f"byte of every output is identical to the run stamped at "
        f"{stamp.get('executed_at', 'unknown')}"
    )
    nb.setdefault("metadata", {})[STAMP_KEY] = stamp
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp["outputs_digest"]


def _splice_alt(
    old_segments: tuple[str, ...], new_segments: tuple[str, ...], carried: str
) -> str | None:
    """将 *carried* 中的文字替换为 *new_segments*，保留插值数值。

    计算生成的替代文本呈现为 ``seg0 + value0 + seg1 + value1 + ...``，
    其中只有数值需要内核生成。数值已经存在于执行输出中，因此修正 f-string 替代文本的文字
    不需要内核：从旧片段之间恢复数值，再用新片段围绕它们重建文本。

    恢复数值时可能静默出错。从左向右寻找下一片段会取首次出现的位置，却未必是分隔位置：
    片段为 ``("IC ", ".")``、已有文本为 ``"IC 0.031."`` 时，``.`` 会匹配数字内部，
    值被读成 ``"0"``，剩下的 ``"031."`` 则被追加到新文字之后。
    输出损坏后又被标为最新，比拒绝更糟。

    因此使用带锚点的正则表达式，分别以贪婪和非贪婪方式切分，仅在两者一致时接受。
    将末片段锚定到字符串末尾，可以拒绝上述错误读法；要求两次切分一致，
    则能捕捉真正存在歧义的替代文本：多种切分都与源代码一致，无法判断 Notebook 原本指哪一种。
    这种情况需要运行。

    无法无歧义地恢复数值，或两份源文本的插值次数不同，就返回 None；
    后者改变的是替代文本对数据的陈述，而非措辞。
    """
    if len(old_segments) != len(new_segments):
        return None
    if len(old_segments) == 1:
        # 没有需要保留的插值，整条替代文本都是文字。
        return new_segments[0] if carried == old_segments[0] else None
    body = "(.*?)".join(re.escape(segment) for segment in old_segments)
    lazy = re.fullmatch(body, carried, re.DOTALL)
    greedy = re.fullmatch("(.*)".join(re.escape(s) for s in old_segments), carried, re.DOTALL)
    if lazy is None or greedy is None or lazy.groups() != greedy.groups():
        return None
    values = lazy.groups()
    rebuilt = new_segments[0]
    for segment, value in zip(new_segments[1:], values, strict=True):
        rebuilt += value + segment
    return rebuilt


def _image_outputs(cell: dict) -> list[dict]:
    """单元格中的图像输出，按产生它们的替代文本调用出现的顺序排列。"""
    return [out for out in cell.get("outputs", []) if "image/png" in (out.get("data") or {})]


def sync_alt(nb_path: Path) -> str:
    """将替代文本修正合入已执行 Notebook，而不重新运行。

    ``sync_prose`` 有意拒绝这种情况：它保留输出，若输出元数据未带有新替代文本，
    就会在 Notebook 仍显示旧句子时将其标为最新。``alt_text_only_drift`` 接受修正后的替代文本，
    但前提是输出已带有它，而此前没有任何机制负责写入。
    这使低成本路径虽有文档，却无法使用：修正 40 秒 Notebook 替代文本的一批工作直接重运行，
    而在耗时数小时的 Notebook 上最需要此路径的另一批工作却无路可走。

    本命令补上缺失的一半。``show_plotly_with_alt`` 将替代文本发布到
    ``metadata["image/png"]["alt"]``，图像则取自从不读取该字符串的 ``fig._repr_mimebundle_()``。
    因此，将修正后的替代文本写入输出元数据，会产生与重运行精确相同的字节，
    检查的声明依然成立，而非被措辞绕开。

    除非替代文本字面量置空后每个代码单元格都相同，否则拒绝，这与 ``alt_text_only_drift`` 的检查一致。
    还要求每条需改写的替代文本都确实可改写：普通字面量直接复制，计算生成的替代文本
    保留输出中已有的数值，并换上周围的新文字；通过变量传入的替代文本则拒绝，
    因为其呈现文本根本不在源代码中。
    """
    py = paired_py(nb_path)
    rel = nb_path.relative_to(REPO_ROOT)
    if py is None:
        raise SystemExit(f"no paired .py for {rel}")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    stamp = nb.get("metadata", {}).get(STAMP_KEY)
    if not stamp:
        raise SystemExit(
            f"{rel} carries no provenance stamp, so there is no executed state to preserve. Run it."
        )
    stamped_blob = stamp["source_py_blob"]
    old = subprocess.run(
        ["git", "cat-file", "blob", stamped_blob],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if old.returncode != 0:
        raise SystemExit(
            f"{rel} is stamped against blob {stamped_blob[:12]}, which is not in this repo, so "
            "the code cells cannot be compared. This is NOT a reason to re-run: it means the .py "
            "that was executed was never stored, which is the normal state for a run against an "
            "uncommitted working tree. Reconstruct that source, check it hashes to the sha above "
            "with `git hash-object <file>`, then `git hash-object -w <file>` to put it in the "
            "store. Stamps written from here on store the blob, so this cannot recur for them."
        )
    old_source = old.stdout
    before = code_cells_only(_comparable(old_source, blank_alts=True))
    after = code_cells_only(_comparable(py.read_text(encoding="utf-8"), blank_alts=True))
    if before is None or after is None:
        raise SystemExit(f"{rel}: could not parse one of the two sources - refusing")
    if before != after:
        where = next(
            (i for i, (a, b) in enumerate(zip(before, after)) if a != b),
            min(len(before), len(after)),
        )
        detail = f"code cell {where + 1} differs"
        if len(before) != len(after):
            detail = f"{len(before)} code cells in the executed source, {len(after)} now"
        raise SystemExit(
            f"{rel}: {detail} for something other than an alt literal, so the outputs on disk "
            "are not the ones this source produces. Re-run the notebook."
        )

    # 在改动任何内容前，先以 Notebook 执行后的原始状态规划每处改写。
    # 这样，只要有一个单元格无法改写，就会拒绝整个命令，而非留下只更新一半的 Notebook；
    # 原子性规则正是为防止这种失败。
    old_bodies = _code_bodies(old_source)
    new_bodies = _code_bodies(py.read_text(encoding="utf-8"))
    nb_code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    if not (len(old_bodies) == len(new_bodies) == len(nb_code_cells)):
        raise SystemExit(
            f"{rel}: {len(old_bodies)} code cells in the executed source, {len(new_bodies)} now, "
            f"{len(nb_code_cells)} in the notebook. Cannot line them up - re-run the notebook."
        )
    plan: list[str] = []
    for cell, old_body, new_body in zip(nb_code_cells, old_bodies, new_bodies, strict=True):
        src = "".join(cell.get("source", []))
        if not any(fn in src for fn in ALT_FUNCS):
            continue
        old_alts = _blank_alts(old_body)
        new_alts = _blank_alts(new_body)
        if old_alts is None or new_alts is None:
            raise SystemExit(f"{rel}: an alt-bearing cell does not parse - refusing")
        outputs = _image_outputs(cell)
        if not (len(old_alts[1]) == len(new_alts[1]) == len(outputs)):
            raise SystemExit(
                f"{rel}: {len(new_alts[1])} alt call(s) in the source against {len(outputs)} "
                "image output(s). The notebook is not the render of this source. Re-run it."
            )
        for old_alt, new_alt, output in zip(old_alts[1], new_alts[1], outputs, strict=True):
            carried = ((output.get("metadata") or {}).get("image/png") or {}).get("alt")
            if isinstance(new_alt, str):
                plan.append(new_alt)
            elif isinstance(new_alt, tuple) and isinstance(old_alt, tuple):
                if carried is None:
                    raise SystemExit(
                        f"{rel}: a computed alt has no text in the executed output, so its "
                        "interpolated values cannot be recovered. Re-run the notebook."
                    )
                spliced = _splice_alt(old_alt, new_alt, carried)
                if spliced is None:
                    raise SystemExit(
                        f"{rel}: a computed alt interpolates a different number of values than "
                        "the executed one, which changes what it asserts about the data rather "
                        "than how it is worded. Re-run the notebook."
                    )
                plan.append(spliced)
            else:
                raise SystemExit(
                    f"{rel}: an alt is passed as a variable, so its rendered text is not in the "
                    "source and cannot be written into the output. Re-run the notebook."
                )

    if not plan:
        raise SystemExit(
            f"{rel}: no alt text to write. If the edit was markdown only, use sync-prose."
        )

    before_counts = _output_counts(nb)
    result = subprocess.run(
        [sys.executable, "-m", "jupytext", "--to", "ipynb", "--update", str(py)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        if "No module named jupytext" in result.stderr:
            raise SystemExit(
                f"{rel}: jupytext is not installed in {sys.executable}. Run this command through "
                "the repository environment with `uv run python`."
            )
        raise SystemExit(f"{rel}: jupytext --update failed:\n{result.stderr}")

    updated = json.loads(nb_path.read_text(encoding="utf-8"))
    after_counts = _output_counts(updated)
    if after_counts != before_counts:
        raise SystemExit(
            f"{rel}: the update changed the outputs, which is the one thing it exists to avoid. "
            "The file has been left as jupytext wrote it; restore it with `git checkout`."
        )

    # 在 Jupytext 刚写入的文件中重新推导计划目标：计划保留的是读取 Notebook 时的对象，
    # 向那些对象写入会被丢弃。
    written = 0
    position = 0
    for cell in updated.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not any(fn in src for fn in ALT_FUNCS):
            continue
        for output in _image_outputs(cell):
            output.setdefault("metadata", {}).setdefault("image/png", {})["alt"] = plan[position]
            position += 1
            written += 1
    if written != len(plan):
        raise SystemExit(
            f"{rel}: planned {len(plan)} alt rewrite(s) but the updated notebook has {written} "
            "image output(s) under alt calls. The file has been left as jupytext wrote it; "
            "restore it with `git checkout`."
        )

    stamp = dict(stamp)
    stamp["source_py_blob"] = git_blob(py, write=True)
    stamp["notes"] = (
        f"alt text synced from the .py at {datetime.now(UTC).isoformat()} without re-executing; "
        f"every code cell is identical to blob {stamped_blob[:12]} once alt literals are blanked, "
        f"and {written} output alt(s) were rewritten to match"
    )
    updated.setdefault("metadata", {})[STAMP_KEY] = stamp
    nb_path.write_text(json.dumps(updated, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return stamp["source_py_blob"]


def _uncomment(line: str) -> str:
    """去除 ``#`` 注释前缀及其后至多一个空格。

    不使用 `lstrip()`。Markdown 的行首空白带有含义，例如嵌套列表项、
    围栏中的 YAML 块或缩进续行；全部去除后呈现的文字就不再是 Notebook 中的文字。
    `07_defining_the_learning_task/10_ml4t_library_ecosystem` 曾有一个四层嵌套的 `features:` 块被展平。
    """
    if line.startswith("# "):
        return line[2:]
    if line.startswith("#"):
        return line[1:]
    return line


def _cmd_prose(args: argparse.Namespace) -> int:
    """打印每份 Notebook 的所有 Markdown 单元格，供不触及代码的审校使用。

    Markdown 已经以注释块形式位于 ``.py`` 的 ``# %% [markdown]`` 标记下，
    因此读取源文件而非 Notebook，无须内核、输出或执行。
    相比直接读文件，此功能只展示讲解文本，并附每个单元格的索引和标签，
    使审校者能将 Notebook 文字作为文档阅读，而无须滚动越过段落间的代码。

    打印的索引是该单元格在 Markdown 单元格中的位置，便于编辑者再次定位；
    ``--all`` 则为所有单元格编号，供需要知道讲解旁边是什么内容的审校者使用。
    """
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".ipynb":
            path = path.with_suffix(".py")
        if not path.exists():
            raise SystemExit(f"no such source: {path}")
        rel = display_path(path)
        cells = _percent_cells(path.read_text(encoding="utf-8"))
        # `_percent_cells` 在任何 `# %%` 之前，以承载 Jupytext 头部的无标记条目开头。
        # 它不是单元格，计入它会使每个位置和总数都增加一；
        # `--all` 曾将一份 35 单元格 Notebook 的第二格显示为 "cell 3 of 36"。
        if cells and not cells[0][0]:
            cells = cells[1:]
        shown = 0
        for i, (marker, kind, body) in enumerate(cells):
            if kind == "code":
                continue
            shown += 1
            tags = re.search(r"tags=(\[[^\]]*\])", marker)
            label = f"{rel}  markdown cell {shown}"
            if args.all:
                label += f"  (cell {i + 1} of {len(cells)})"
            if tags and tags.group(1) not in ("[]", ""):
                label += f"  tags={tags.group(1)}"
            print(f"\n=== {label} ===")
            for line in body.splitlines():
                print(_uncomment(line))
        if shown == 0:
            print(f"{rel}: no markdown cells")
    return 0


def _cmd_sync_alt(args: argparse.Namespace) -> int:
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".py":
            path = path.with_suffix(".ipynb")
        blob = sync_alt(path)
        print(f"alt text synced {path.relative_to(REPO_ROOT)}: source_py_blob={blob[:12]}")
    return 0


def _cmd_sync_imports(args: argparse.Namespace) -> int:
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".py":
            path = path.with_suffix(".ipynb")
        blob = sync_imports(path)
        print(f"imports synced {path.relative_to(REPO_ROOT)}: source_py_blob={blob[:12]}")
    return 0


def _cmd_sync_inert(args: argparse.Namespace) -> int:
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".py":
            path = path.with_suffix(".ipynb")
        blob = sync_inert(path, args.reason)
        print(f"inert edit synced {path.relative_to(REPO_ROOT)}: source_py_blob={blob[:12]}")
    return 0


def _cmd_sync_paths(args: argparse.Namespace) -> int:
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".py":
            path = path.with_suffix(".ipynb")
        digest = sync_paths(path)
        if not digest:
            print(
                f"paths synced {path.relative_to(REPO_ROOT)}: stamp predates outputs_digest, nothing to re-stamp"
            )
            continue
        print(f"paths synced {path.relative_to(REPO_ROOT)}: outputs_digest={digest[:12]}")
    return 0


def _cmd_sync_plotly(args: argparse.Namespace) -> int:
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".py":
            path = path.with_suffix(".ipynb")
        digest = sync_plotly(path)
        if not digest:
            print(
                f"plotly stripped {path.relative_to(REPO_ROOT)}: stamp predates outputs_digest, nothing to re-stamp"
            )
            continue
        print(f"plotly stripped {path.relative_to(REPO_ROOT)}: outputs_digest={digest[:12]}")
    return 0


def _cmd_sync_prose(args: argparse.Namespace) -> int:
    for name in args.notebooks:
        path = Path(name).resolve()
        if path.suffix == ".py":
            path = path.with_suffix(".ipynb")
        blob = sync_prose(path)
        print(f"prose synced {path.relative_to(REPO_ROOT)}: source_py_blob={blob[:12]}")
    return 0


def _cmd_stamp(args: argparse.Namespace) -> int:
    if args.production:
        parameters: dict[str, object] = {}
    else:
        try:
            parameters = json.loads(args.parameters)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--parameters is not valid JSON: {exc}") from exc
        if not isinstance(parameters, dict):
            raise SystemExit("--parameters must be a JSON object of override name to value")
    s = stamp_notebook(
        Path(args.notebook).resolve(),
        args.executor,
        args.notes,
        parameters=parameters,
        allow_unchanged_outputs=args.allow_unchanged_outputs,
    )
    print(
        f"stamped {args.notebook}: source_py_blob={s['source_py_blob'][:12]} "
        f"executor={s['executor']} production={s['production']}"
    )
    return 0


def _cmd_clear(args: argparse.Namespace) -> int:
    """移除 Notebook 的输出、执行计数和来源记录。

    结果可以提交：它不声称对应任何运行，因此不存在过时的运行声明。
    在编辑 ``.py`` 之后、Notebook 重新执行之前使用，
    使修正可以通过一次提交进入 ``main``，而非等待运行。
    """
    cleared = 0
    for name in args.notebooks:
        nb_path = Path(name).resolve()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        nb.get("metadata", {}).pop(STAMP_KEY, None)
        nb.get("metadata", {}).pop("papermill", None)
        kept = []
        for cell in nb.get("cells", []):
            if cell.get("cell_type") == "code":
                cell["outputs"] = []
                cell["execution_count"] = None
                cell.get("metadata", {}).pop("papermill", None)
                cell.get("metadata", {}).pop("execution", None)
                if "injected-parameters" in (cell.get("metadata", {}).get("tags") or []):
                    continue
            kept.append(cell)
        nb["cells"] = kept
        nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"cleared {display_path(nb_path)}")
        cleared += 1
    if not cleared:
        print("nothing to clear")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    only = {str(Path(p)) for p in args.paths} or None
    orphaned: list[str] = []
    since_ref: str | None = None
    if args.since:
        if only is not None:
            print("check: pass --since or paths, not both", file=sys.stderr)
            return 2
        merge_base = not args.no_merge_base
        # 在范围检查提前返回之前执行：按构造，check_all 看不到失去源文件的 Notebook；
        # 若改动仅删除 .py，范围内就没有可报告它的对象。
        orphaned = notebooks_orphaned_since(args.since, merge_base=merge_base)
        scope = notebooks_changed_since(args.since, merge_base=merge_base)
        only = {str(nb.relative_to(REPO_ROOT)) for nb in scope}
        since_ref = _fork_point(args.since) if merge_base else args.since
        if not only and not orphaned:
            print(f"notebook sync OK: no notebook is changed relative to {args.since}")
            return 0
        if scope:
            print(f"checking {len(scope)} notebook(s) changed relative to {args.since}:")
            for nb in scope:
                print(f"  {nb.relative_to(REPO_ROOT)}")
            print()
    result = check_all(strict=args.strict, only=only)
    stale, testmode, contradicted, unverified, alt_only, hollow = result[:6]
    outputs_changed, library_drift, undigested = result[6:]
    lost = destamped(ref=since_ref, only=only)
    fail = bool(
        stale or testmode or contradicted or lost or hollow or orphaned or outputs_changed
    ) or (args.strict and bool(unverified))
    if orphaned:
        print(
            "ORPHANED (the paired .py was deleted but the rendered .ipynb was kept — "
            "restore the source or delete the notebook with it):"
        )
        for r in orphaned:
            print(f"  {r}")
    if hollow:
        print(
            "HOLLOW (carries a provenance stamp over a notebook with no trace of a run — "
            "a run that left nothing behind; clear the notebook or re-execute it):"
        )
        for r in hollow:
            print(f"  {r}")
    if lost:
        print("DE-STAMPED (carried a provenance stamp where this branch forked, and does not now):")
        for r in lost:
            print(f"  {r}")
    if stale:
        prose, alt, imports, executable = [], [], [], []
        for r in stale:
            nb_path = REPO_ROOT / r
            py = paired_py(nb_path)
            stamped = (
                json.loads(nb_path.read_text(encoding="utf-8"))
                .get("metadata", {})
                .get(STAMP_KEY, {})
                .get("source_py_blob")
            )
            if py is None or not stamped:
                executable.append(r)
            elif drift_is_prose_only(stamped, py):
                prose.append(r)
            elif drift_is_alt_and_prose_only(stamped, py):
                alt.append(r)
            elif drift_is_unused_import_only(stamped, py)[0]:
                imports.append(r)
            else:
                executable.append(r)
        if prose:
            print(
                "STALE, prose only (no code cell moved - fold it in, do NOT re-run:\n"
                "  uv run python .github/scripts/notebook_provenance.py sync-prose <nb.py>):"
            )
            for r in prose:
                print(f"  {r}")
        if alt:
            print(
                "STALE, alt text and prose only (no code cell moved for anything but an alt "
                "literal - fold it in, do NOT re-run:\n"
                "  uv run python .github/scripts/notebook_provenance.py sync-alt <nb.py>):"
            )
            for r in alt:
                print(f"  {r}")
        if imports:
            print(
                "STALE, unreferenced imports removed (no code cell moved for anything else - "
                "fold it in, do NOT re-run:\n"
                "  uv run python .github/scripts/notebook_provenance.py sync-imports <nb.py>):"
            )
            for r in imports:
                print(f"  {r}")
        if executable:
            print(
                "STALE (a code cell changed since the notebook was executed - re-run in the "
                "canonical env):"
            )
            for r in executable:
                print(f"  {r}")
    if testmode:
        print(
            "TEST-MODE (committed a run with papermill parameter overrides — must be production):"
        )
        for r in testmode:
            print(f"  {r}")
    if contradicted:
        print(
            "CONTRADICTED (the stamp disagrees with the injected-parameters cell in the "
            "committed notebook — re-stamp the run that produced these outputs):"
        )
        for r in contradicted:
            print(f"  {r}")
    if outputs_changed:
        print(
            "OUTPUTS CHANGED (the stored outputs are not the ones the stamped run "
            "produced — the notebook was edited, or a run exited without rewriting it; "
            "re-execute and re-stamp, or clear it):"
        )
        for r in outputs_changed:
            print(f"  {r}")
    if alt_only:
        print(
            "ALT-TEXT ONLY (the .py drifted from its stamp only in figure alt text the "
            "outputs already carry, so re-executing could not change them — allowed):"
        )
        for r in alt_only:
            print(f"  {r}")
    if library_drift:
        print(
            "LIBRARY DRIFT (repository code this notebook imports has moved since it "
            "was executed, so its outputs may describe code no longer in the tree — "
            "advisory, re-run when the numbers matter):"
        )
        for r in library_drift:
            print(f"  {r}")
    if unverified:
        verb = "UNVERIFIED (no provenance stamp"
        verb += (
            " — FAILING under --strict):" if args.strict else " — advisory, backfill over time):"
        )
        print(verb)
        for r in unverified:
            print(f"  {r}")
    if not fail:
        print(
            f"notebook sync OK: {len(stale)} stale, {len(testmode)} test-mode, "
            f"{len(contradicted)} contradicted, {len(alt_only)} alt-text-only, "
            f"{len(outputs_changed)} outputs-changed, {len(library_drift)} library-drift "
            f"(advisory), {len(undigested)} stamped before the digests existed, "
            f"{len(unverified)} unverified (advisory)"
        )
    return 1 if fail else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("stamp", help="write a provenance stamp into a notebook")
    sp.add_argument("notebook")
    sp.add_argument("--executor", required=True, help="environment label, e.g. ml4t-gpu / local-uv")
    sp.add_argument("--notes", default=None)
    sp.add_argument(
        "--allow-unchanged-outputs",
        action="store_true",
        help=(
            "stamp even though the .py moved and the outputs did not - for a notebook "
            "genuinely deterministic enough that the change altered nothing it prints"
        ),
    )
    # 参数由执行者声明；工具不会从其他进程写入的 Notebook 元数据中推断参数。见模块文档字符串。
    params = sp.add_mutually_exclusive_group(required=True)
    params.add_argument(
        "--production", action="store_true", help="this run used no parameter overrides"
    )
    params.add_argument(
        "--parameters",
        help="JSON object of the overrides this run used, e.g. '{\"MAX_SYMBOLS\": 5}'",
    )
    sp.set_defaults(func=_cmd_stamp)

    cp = sub.add_parser("check", help="gate: fail on stale or test-mode stamped notebooks")
    cp.add_argument("--strict", action="store_true", help="also fail on unstamped notebooks")
    cp.add_argument(
        "paths",
        nargs="*",
        help="restrict the scan to these files (the pre-commit gate passes the staged ones); "
        "with none given, the whole tree is scanned",
    )
    cp.add_argument(
        "--since",
        default=None,
        metavar="REF",
        help="check only notebooks this change touched relative to REF (e.g. origin/main), "
        "counting a notebook as touched when its paired .py changed. This is the merge "
        "gate: CI passes the PR base here",
    )
    cp.add_argument(
        "--no-merge-base",
        action="store_true",
        help="diff REF..HEAD instead of REF...HEAD — use for a push, where the question is "
        "what the published tree becomes relative to the previous tip, not what a branch "
        "adds on top of a base",
    )
    cp.set_defaults(func=_cmd_check)

    lp = sub.add_parser(
        "clear",
        help="strip outputs and the stamp so an edited notebook can be committed unexecuted",
    )
    lp.add_argument("notebooks", nargs="+")
    lp.set_defaults(func=_cmd_clear)

    yp = sub.add_parser(
        "sync-prose",
        help="fold a prose-only .py edit into the executed .ipynb, keeping its outputs",
        description=(
            "For a change that touches only markdown - rewording, merging, deleting or "
            "adding a markdown cell. Refuses if any code cell moved, so it cannot be used "
            "to commit an untested change; the notebook is not re-executed and the stamp "
            "keeps the time and executor of the run that produced the outputs."
        ),
    )
    yp.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    yp.set_defaults(func=_cmd_sync_prose)

    sp = sub.add_parser(
        "sync-paths",
        help="fold the path sanitizer's rewrite into the executed .ipynb, keeping its outputs",
        description=(
            "For a notebook whose only change is `sanitize_notebook_paths.py` rewriting a "
            "machine-specific path out of a cell output. Re-running cannot fix that - it "
            "writes the current worktree's path instead - so the stamp keeps its executed_at "
            "and executor and only outputs_digest moves. Refuses unless the file on disk is "
            "exactly the committed notebook with the sanitizer applied."
        ),
    )
    sp.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    sp.set_defaults(func=_cmd_sync_paths)

    gp = sub.add_parser(
        "sync-plotly",
        help="fold the Plotly JSON strip into the executed .ipynb, keeping its outputs",
        description=(
            "For a notebook whose only change is `strip_plotly_json.py` removing the "
            "embedded Plotly payload from outputs that already carry a static image of the "
            "same figure. Re-running cannot fix that - it writes the payload straight back - "
            "so the stamp keeps its executed_at and executor and only outputs_digest moves. "
            "Refuses unless the file on disk is exactly the committed notebook re-stripped."
        ),
    )
    gp.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    gp.set_defaults(func=_cmd_sync_plotly)

    pp = sub.add_parser(
        "prose",
        help="print every markdown cell, for a review pass that touches no code",
        description=(
            "Reads the paired .py, where markdown cells are comment blocks, and prints only "
            "the prose with each cell's index and tags. Nothing is executed and nothing is "
            "written. Edit the .py and fold the result in with sync-prose."
        ),
    )
    pp.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    pp.add_argument(
        "--all",
        action="store_true",
        help="also number each markdown cell among all cells, not only among the markdown ones",
    )
    pp.set_defaults(func=_cmd_prose)

    ap_alt = sub.add_parser(
        "sync-alt",
        help="fold an alt-text correction into the executed .ipynb, keeping its outputs",
        description=(
            "For a change that touches only figure alt text. Writes the corrected alt into "
            "the output metadata as well as the source, which is what makes the notebook "
            "genuinely current rather than merely re-stamped: the image bytes never depend "
            "on the alt string, so the result is the file a re-run would produce. Refuses if "
            "any code cell moved for any other reason, if an alt is passed as a variable, or "
            "if a computed alt interpolates a different number of values than the executed "
            "one. Use sync-prose for a markdown-only edit."
        ),
    )
    ap_alt.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    ap_alt.set_defaults(func=_cmd_sync_alt)

    ap_imp = sub.add_parser(
        "sync-imports",
        help="fold the removal of unreferenced imports into the executed .ipynb",
        description=(
            "For a change that removes only imports no code cell references. Rule 6 already "
            "says such a fix does not owe a re-run; this is what lets it past the gate, which "
            "compares whole blobs and cannot tell one edit from another. Refuses if a code "
            "cell moved for any other reason, if an import was added, if the .py still carries "
            "an unused import, or if a removed import carried `# noqa: F401` or any other "
            "comment - that comment is the only signal in the source that an unreferenced "
            "import is load-bearing. Records every removed binding in the stamp."
        ),
    )
    ap_imp.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    ap_imp.set_defaults(func=_cmd_sync_imports)

    ap_inert = sub.add_parser(
        "sync-inert",
        help="fold a code edit that cannot change what the executed run computed",
        description=(
            "The last resort of the sync-* family, for an inert edit none of the others "
            "recognises - a guard the run's own parameters already decided, an argument that "
            "enters no stored identity. It checks everything but the claim: the outputs must "
            "still be byte-identical to the recorded run's, the .py must have moved, and the "
            ".ipynb source is rebuilt from the .py. The claim itself goes in --reason and is "
            "written into the stamp, which keeps executed_at, executor and outputs_digest."
        ),
    )
    ap_inert.add_argument("notebooks", nargs="+", help=".ipynb or .py paths")
    ap_inert.add_argument(
        "--reason",
        required=True,
        help="why this edit cannot change what the run computed",
    )
    ap_inert.set_defaults(func=_cmd_sync_inert)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
