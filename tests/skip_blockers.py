"""以可检查的形式描述 ``skip: true`` 在 ``overrides.yaml`` 中所声称的条件。

``skip_reason`` 只是说明文字，不会导致检查失败。无论理由正确、过时，还是从未成立，测试套件都会保持绿色，因此理由错误的笔记本会一直被排除在 CI 之外，
且不会暴露原因。本文件中的三个理由在编写时都是错误的：一个提到已存在数月的 fixture；一个描述了笔记本并不会抛出的拒绝异常；另一个用于会通过的笔记本。

因此，每项 skip 都会在说明文字旁声明其依据条件：

    15_causal_estimation/10_case_study_insights:
      skip: true
      skip_reason: "..."
      skip_blocker:
        absent_fixture_path: futures/market/contract_definitions.parquet

``blocker_unmet_reason`` 在条件仍成立时返回理由，条件失效后返回 ``None``。只有在它返回理由时，skip 才会生效；fixture 增加文件、镜像安装模块或 registry 增加可选 candidate 后，skip 会自动失效。
若声明条件已经失效，``tests/test_skip_blockers.py`` 会让构建失败，因此退役会以红灯测试显式表现，而不会造成静默缺口。

``tests/awaiting_rebuild.py`` 使用相同机制，但指向另一个 registry。它针对维护者自己的产物进行检查（``ML4T_ARTIFACT_ROOT``）；
``overrides.yaml`` 在 ``case_studies/sp500_options/11_model_analysis`` 中说明了为何它不适合判断 CI fixture 的 skip 条件——
维护者的 registry 可能在任何已运行模型的工作站上都满足条件，但 CI 任务实际使用的 fixture 中仍然没有相关数据。此处所有判断都基于 fixture：
文件来自 ``ML4T_DATA_PATH``，registry 来自已播种的 ``ML4T_OUTPUT_DIR``。``ML4T_DATA_PATH`` 只有在解析到
``ml4t/third-edition-test-data`` 的 checkout 时才指向 fixture；本机上的该路径指向维护者的完整数据集，其中包含三项声明所说 fixture 缺少的原始 captures。
因此，如果根目录不是该 checkout，就会抛出 ``NotTheFixture``，而不会替 fixture 作出判断。

**条件必须属于 FIXTURE，而不能依赖 job 正在构建的 workspace。**
blocker 会在笔记本测试运行时评估；``cs-*`` job 会按顺序在同一个 workspace 中运行某个案例研究的各个 stage，因此到后期 stage 执行时，
前面的 stage 注册的数据已经存在。最初为 fx_pairs 的 holdout 笔记本声明了
``no_canonical_selection`` blocker；单独运行时确实能正确测出它们的拒绝行为，但在 job 中，上游 stage 会注册一个可选的 validation rank-1；
blocker 因而在 job 执行中途失效，skip 被解除，三个笔记本便都因 ORIGINAL reason 所指明的条件而失败——fixture 不包含相应的 candidate set。
fixture 永远不会携带的指定 set 或 population，比“registry 当前会解析出什么”更稳定。

有两种情况无法在运行过程中判定，因此代码会明确说明，而不会假装能够判断：
``external``（runner 不具备的服务、凭据或设备）和 ``fixture_shortfall``（fixture 的精简数据不足以满足笔记本需求）。
两者都会由 ``test_skip_blockers.py`` 检查：``external`` 不得用于 per-commit 层级，而 ``fixture_shortfall`` 必须记录最近一次实际运行笔记本确认理由的日期。
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

DECIDABLE_KINDS = (
    "absent_fixture_path",
    "no_canonical_selection",
    "absent_population",
    "absent_candidate_set",
)
UNDECIDABLE_KINDS = ("external", "fixture_shortfall")
KINDS = DECIDABLE_KINDS + UNDECIDABLE_KINDS


class UndecidableHere(Exception):
    """blocker 确实成立，但无法在当前进程中进行判定。"""


class NotTheFixture(UndecidableHere):
    """数据根目录已解析，但它不是声明所针对的 CI fixture。

    它与其他 ``UndecidableHere`` 情况不同，因为两者需要不同处理："the fixture is here and the seeding produced no registry" 表示被守卫检查的流程静默失败，
    应明确报错；而 "this machine holds a different dataset" 并不表示有故障，应作为状态报告。
    """


def declared_kind(declaration: dict) -> str:
    """返回声明中指定的唯一 kind；否则抛出异常。"""
    named = [kind for kind in KINDS if kind in declaration]
    if len(named) != 1:
        raise ValueError(
            f"skip_blocker must name exactly one of {', '.join(KINDS)}; got {sorted(declaration)}"
        )
    return named[0]


#: CI fixture 所属的仓库。所有挂载该 fixture 的站点都会通过 ``actions/checkout`` 检出 ``ref: ci``（见 ``.github/workflows/*.yml``，并由
#: ``tests/test_ci_records_the_fixture_it_read.py`` 固定校验）；``ML4T_DATA_PATH`` 指向该 checkout 中的 ``data/``。其他数据根目录都不是它的 checkout。
_FIXTURE_REPO = "third-edition-test-data"


def _checkout_remote(directory: Path) -> str | None:
    """返回包含 *directory* 的 checkout 的 ``origin`` URL；若 *directory* 既不在 checkout 内，也不是 checkout 根目录，则返回 None。

    ``git config`` 会从 *directory* 开始逐级向上查找，因此此函数既适用于数据根目录，也适用于其上方的 checkout 根目录。
    """
    try:
        completed = subprocess.run(
            ["git", "-C", str(directory), "config", "--get", "remote.origin.url"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def is_ci_fixture(root: Path) -> bool:
    """判断 *root* 是否为 CI fixture 的数据目录，而不是其他数据根目录。"""
    return _FIXTURE_REPO in (_checkout_remote(root) or "")


def _fixture_root() -> Path | None:
    """返回 CI fixture 的数据目录；若当前进程没有解析出数据根目录，则返回 None。

    如果已解析出数据根目录、但它不是 fixture，则抛出 ``NotTheFixture``。条件必须是 fixture 的属性，而 ``_resolve_data_path`` 返回的是本机实际拥有的数据目录：
    在维护者工作站上，它指向完整数据集，其中包含 fixture 有意不提供的原始 captures 和 contract 定义；若用它进行检查，就会将三个仍有效的声明误判为已过期。
    这与本模块 docstring 中拒绝使用 ``ML4T_ARTIFACT_ROOT`` 的原因相同，只是检查工具换了一种。
    """
    from tests.conftest import _resolve_data_path

    root = _resolve_data_path()
    if root is None:
        return None
    if not is_ci_fixture(root):
        raise NotTheFixture(
            f"{root} is a data root but not a checkout of {_FIXTURE_REPO}, so a file "
            "under it says nothing about what the CI fixture ships"
        )
    return root


def _fixture_registry(case_study: str) -> Path | None:
    """返回 CI job 实际读取的 registry，而不是维护者的 registry。"""
    output_dir = os.environ.get("ML4T_OUTPUT_DIR")
    if not output_dir:
        return None
    db = Path(output_dir) / case_study / "run_log" / "registry.db"
    return db if db.is_file() else None


def _distinct(db: Path, table: str, column: str) -> set[str] | None:
    """返回 ``column`` 的不同取值；若表不存在或不可读，则返回 None。"""
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    except sqlite3.OperationalError:
        return None
    try:
        if not con.execute(
            "select 1 from sqlite_master where type = 'table' and name = ?", (table,)
        ).fetchone():
            return None
        return {str(row[0]) for row in con.execute(f"select distinct {column} from {table}")}
    except sqlite3.DatabaseError:
        # 当前 schema 无法读取的 registry，笔记本也无法读取。
        return None
    finally:
        con.close()


def _names(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    return [str(name) for name in value]


def blocker_unmet_reason(declaration: dict) -> str | None:
    """返回 skip 仍适用的原因；条件失效后返回 ``None``。

    如果条件依赖当前进程不具备的内容——尚未填充的 fixture 根目录或尚未构建的已播种 registry——则抛出 ``UndecidableHere``。
    调用方决定这表示什么：在笔记本运行中“保留 skip”，而在守卫测试中“报告未能判定”；两者都不能将其解读为“blocker 已解除”。
    """
    kind = declared_kind(declaration)

    if kind == "absent_fixture_path":
        root = _fixture_root()
        if root is None:
            raise UndecidableHere("no ML4T_DATA_PATH to measure against")
        relative = str(declaration[kind])
        # 使用 glob，因为条件通常是“没有这种形态的文件”，而不是“某个确切路径缺失”；在关键场景下两者不同：IEX 笔记本通过
        # `iex/deep/*.pcap.gz` 和 `load_iex_hist(get_raw_files=True)` 读取数据，因此若声明只指向它不会打开的
        # `raw/` 目录，即使 captures 已落盘，条件仍会一直成立。
        if any(char in relative for char in "*?["):
            if not any(root.glob(relative)):
                return f"the CI fixture carries no file matching {relative}"
            return None
        if not (root / relative).exists():
            return f"the CI fixture carries no {relative}"
        return None

    if kind == "no_canonical_selection":
        case_study = declaration[kind]["of"]
        if _fixture_registry(case_study) is None:
            raise UndecidableHere(f"no seeded registry for {case_study}")
        from case_studies.utils import strategy_analysis

        try:
            strategy_analysis.resolve_canonical_rank1_lineage(case_study)
        except strategy_analysis.NoSelectableCandidates as refusal:
            return f"the fixture registry has no selectable {case_study} candidate: {refusal}"
        return None

    if kind == "absent_population":
        spec = declaration[kind]
        case_study = spec["of"]
        db = _fixture_registry(case_study)
        if db is None:
            raise UndecidableHere(f"no seeded registry for {case_study}")
        wanted = _names(spec["names"])
        present = _distinct(db, "official_populations", "name") or set()
        absent = [name for name in wanted if name not in present]
        if absent:
            return (
                f"the fixture registry has no official population named "
                f"{', '.join(repr(name) for name in absent)}"
            )
        return None

    if kind == "absent_candidate_set":
        spec = declaration[kind]
        case_study = spec["of"]
        db = _fixture_registry(case_study)
        if db is None:
            raise UndecidableHere(f"no seeded registry for {case_study}")
        wanted = _names(spec["names"])
        present = _distinct(db, "candidate_sets", "name") or set()
        absent = [name for name in wanted if name not in present]
        if absent:
            return (
                f"the fixture registry ships no candidate set named "
                f"{', '.join(repr(name) for name in absent)}"
            )
        return None

    if kind == "external":
        return f"the runner has no {declaration[kind]}"

    if kind == "fixture_shortfall":
        spec = declaration[kind]
        return f"{spec['note']} (last confirmed by running it on {spec['verified']})"

    raise AssertionError(f"unreachable kind {kind!r}")


def confirmation_age_days(declaration: dict, *, today: date | None = None) -> int | None:
    """返回 ``fixture_shortfall`` 上次确认距今的天数；其他 kind 返回 None。"""
    if declared_kind(declaration) != "fixture_shortfall":
        return None
    verified = declaration["fixture_shortfall"]["verified"]
    if not isinstance(verified, date):
        verified = date.fromisoformat(str(verified))
    return ((today or date.today()) - verified).days


def skip_declarations(overrides: dict) -> dict[str, dict]:
    """返回所有 ``skip: true`` 条目，并使用 ``get_overrides`` 相同的键。"""
    return {
        key: value
        for key, value in overrides.items()
        if isinstance(value, dict) and value.get("skip") is True
    }


def per_commit_tier(row: dict) -> bool:
    """判断该条目若未被跳过，是否会在 per-commit 测试套件中运行。"""
    return str(row.get("tier", "per_commit")) == "per_commit"


def unknown_keys(declaration: dict, kind: str) -> Sequence[str]:
    return sorted(set(declaration) - {kind})


def honoured_skip_reason(overrides: dict) -> str | None:
    """返回跳过该笔记本的原因；若 skip 不再适用，则返回 ``None``。

    blocker 声明过期后，skip 就不再适用，因此无需修改任何文件，笔记本便会再次运行；这与 ``awaiting_rebuild`` 的自动退役契约相同。
    若此处无法测量条件（没有 fixture 根目录或已播种的 registry），则继续保留 skip：无法测量并不能证明条件已经消失。
    """
    if not overrides.get("skip"):
        return None
    reason = overrides.get("skip_reason", "marked skip in overrides")
    declaration = overrides.get("skip_blocker")
    if not declaration:
        return reason
    try:
        if blocker_unmet_reason(declaration) is None:
            return None
    except UndecidableHere:
        return reason
    return reason
