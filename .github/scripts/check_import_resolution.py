#!/usr/bin/env python3
"""任何已发布的 ``.py`` 文件导入不存在的模块时，检查失败。

本检查针对第 21 章那一类缺陷：``03_market_making_ppo.py`` 发布给读者时包含
``from market_making_env import ...``，但 ``market_making_env.py`` 从未加入仓库。
每个打开该 Notebook 的读者都会在导入单元格遇到 ``ModuleNotFoundError``。

此检查有意采用**静态**方式，不执行任何导入，也无须安装依赖，
因此可以在每个 PR 的快速 ``guards`` 任务中运行，而非仅在已构建的 Docker 镜像内运行。
导入名称满足以下任一条件即通过：

1. 属于 Python 标准库；或
2. 能从该文件实际 ``sys.path`` 上的目录解析到本仓库中的文件：文件自身目录、仓库根目录、
   运行 Notebook 所用的某个祖先目录，或文件自行插入的路径；并检查点分名称的每个组成部分；或
3. 是已声明的第三方依赖，以其实际导入名称使用。声明来源包括 ``pyproject.toml`` dependencies、
   可选依赖组、dependency-groups、``uv.lock``，以及仅存在于非默认 Docker 镜像的包所对应的
   ``IMAGE_OVERRIDES``。

相对导入以发起导入的文件所属包为基准解析，两种形式都要求磁盘上存在模块：
``from .mod import x`` 需要 ``mod.py``，``from . import x`` 需要 ``x.py``。

排除这些情况后，其他导入就是作者预期存在于仓库中、实际却缺失的模块。

**本检查有意不检查代码何时运行。**它只回答一个问题：此文件可见的位置是否存在该名称的模块，
而不判断导入时的执行顺序。因此会留下两种相反方向的情况，两者都被接受：

* **误报：这里报告问题，运行时却可工作。**``from . import NAME`` 中的 ``NAME``
  若只是由包的 ``__init__.py`` 绑定的常量、函数或重新导出的对象，是合法 Python，仍会被标记。
  要求磁盘上存在模块，才能封住这类缺陷：``deepm/__init__.py`` 使用
  ``from . import configs, dataset, ...``；一旦初始化文件绑定的名称也算解析成功，
  判断其中九个子模块哪些必须存在，就需要静态模拟执行顺序。本仓库没有文件采用被拒绝的形式；
  若有，本脚本会报告具体失败位置，并可用一行修复（``from .constants import NAME``）。
* **漏报：这里通过，运行时却失败。**文件中任何位置的 ``sys.path`` 修改都会被计入，
  因此放在导入之后，或从未调用的函数内部的修改也会被认可。执行受影响的导入时，
  会引发 ``ModuleNotFoundError``：模块级导入会立即报错，
  延迟到函数或分支中的导入则在首次执行到它时报错。

这两种情况都不会静默发生，这使它们区别于本检查要防止的缺陷：
前者会让 CI 停止，并指出文件和行号；后者会让执行该导入的人遇到错误。
为消除它们而静态模拟 Python 执行顺序，带来的误报多于收益，因此检查约定仍限于模块是否存在。

``sys.path`` 条目按表达式读取，而非从中搜集字面量，因此 ``REPO_ROOT / "sub"``
与 ``EXTERNAL_ROOT / "sub"`` 不是同一条目：名称绑定的赋值决定目录是否属于检出目录。
只理解这些文件实际使用的表达方式：``Path(__file__)``、``.resolve()``、``.parent``、
``.parents[n]``、``/``，以及在模块级仅绑定一次的名称。
以其他方式构建的条目不提供解析根目录，因此其下无法解析的导入会被报告，而非放行。

因此，添加依赖意味着在 ``pyproject.toml`` 中声明它，这本来就是必须的。
只有包的*导入*名称与*分发包*名称不同（如 ``beautifulsoup4`` 对应 ``bs4``）时才需要映射条目；
该映射已存在于 ``envs/test_all_imports.py``，本检查复用它，而非维护另一份副本。
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from collections import Counter
from functools import lru_cache, partial
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envs.scan_imports import SKIP_DIRS, STDLIB  # noqa: E402
from envs.test_all_imports import IMPORT_MAP  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

# 导入名称 -> 提供它的分发包，由仓库在 envs/test_all_imports.py 中
# 唯一的规范映射反转而得。
IMPORT_ALIASES: dict[str, str] = {imp: dist for dist, imp in IMPORT_MAP.items()}


def _normalize(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def declared_dependencies(root: Path) -> set[str]:
    """``pyproject.toml`` 中任何位置声明的每个分发包名称。"""
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = data.get("project", {})
    specs: list[str] = list(project.get("dependencies", []))
    for group in (project.get("optional-dependencies") or {}).values():
        specs.extend(group)
    for group in (data.get("dependency-groups") or {}).values():
        specs.extend(s for s in group if isinstance(s, str))
    return {_normalize(re.split(r"[<>=!\[;~ ]", s)[0]) for s in specs}


def locked_distributions(root: Path) -> set[str]:
    """``uv.lock`` 中的每个分发包，即读者获得的已解析环境。

    使用锁文件而非仅使用 ``pyproject.toml``，可以识别 Notebook 直接导入的传递依赖
    （``joblib``、``networkx``），无须手工维护清单。
    """
    lock = root / "uv.lock"
    if not lock.is_file():
        return set()
    data = tomllib.loads(lock.read_text(encoding="utf-8"))
    return {_normalize(pkg["name"]) for pkg in data.get("package", []) if "name" in pkg}


def third_party_names(root: Path) -> set[str]:
    """合理预期应来自 site-packages 的导入名称。

    每个分发包只贡献其实际导入名称。声明 ``scikit-learn`` 允许 ``import sklearn``，
    不允许 ``import scikit_learn``；后者会在运行时失败，因此在此接受它会造成漏报。

    两侧有意采用不同的大小写处理。**分发包**名称不区分大小写（PEP 503），
    因此查找时予以规范化；**导入**名称则不同：Linux 上的 ``import NumPy``
    会引发 ``ModuleNotFoundError``，因此这里返回的名称保留实际导入时的大小写，调用者必须精确匹配。
    从分发包名称*推导*导入名称时，使用规范化后的形式，也就是几乎所有分发包实际采用的小写形式。
    例外由 ``IMPORT_MAP`` 处理；导入名称含大写字母的包，与名称完全不同的包一样，都需要在其中添加条目。
    """
    from envs.scan_imports import IMAGE_OVERRIDES

    dist_to_import = {_normalize(dist): imp for dist, imp in IMPORT_MAP.items()}
    available = declared_dependencies(root) | locked_distributions(root)
    names = set()
    for dist in available:
        mapped = dist_to_import.get(dist)
        names.add(mapped if mapped is not None else _normalize(dist))
    # IMAGE_OVERRIDES 以导入名称为键，因此也按原样采用这些名称。
    names.update(IMAGE_OVERRIDES)
    return names


def imports_with_lines(path: Path) -> list[tuple[str, int, int]]:
    """以 ``(name, lineno, level)`` 形式返回 ``path`` 中的导入名称。

    保留完整点分名称。即使 ``utils`` 存在，``from utils.missing import x``
    也会引发 ``ModuleNotFoundError``，因此解析必须遍历完整路径；
    只有依赖*分类*使用顶层部分。

    ``level`` 是相对导入深度：绝对导入为 0，``from . import x`` 为 1，
    ``from .. import x`` 为 2。相对导入按定义指向仓库文件，因此要检查，而非跳过。

    ``from . import x`` 会贡献每个导入别名，因为 ``x`` 就是请求的模块名。
    保留 ``lineno`` 用于错误消息。
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return []
    found: list[tuple[str, int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((alias.name, node.lineno, 0))
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                if node.module:
                    found.append((node.module, node.lineno, node.level))
                else:
                    for alias in node.names:
                        found.append((alias.name, node.lineno, node.level))
            elif node.module:
                found.append((node.module, node.lineno, 0))
    return found


#: 语法用于保存单个已绑定标识符的字段。检查字段而非节点类型，
#: 意味着即使某种绑定形式未在任何地方列举，例如 match 语句捕获、类型参数，
#: 或未来版本新增的形式，仍能被捕捉：``name`` 覆盖
#: ``FunctionDef``/``ClassDef``/``ExceptHandler``/``MatchAs``/``MatchStar``/``TypeVar``，
#: ``arg`` 覆盖参数，``rest`` 覆盖 ``MatchMapping``。
#: 赋值则通过 ``ast.Name`` 绑定，并在那里检查。
_BINDING_FIELDS = ("name", "arg", "rest")


def _binds_the_name(node: ast.AST, name: str) -> bool:
    """若 ``node`` 通过标识符字段绑定 ``name``，则返回 True。

    ``global sys`` 与 ``nonlocal sys`` 不是绑定，只说明赋值写入哪个作用域；
    赋值本身属于 ``ast.Name`` 存储操作，会单独检查。
    将声明视为绑定，曾导致一个只在函数内读取 ``sys.path`` 的文件被拒绝。
    """
    return any(getattr(node, field, None) == name for field in _BINDING_FIELDS)


def _sys_is_the_module(tree: ast.Module) -> bool:
    """若此文件中的名称 ``sys`` 指向标准库模块，则返回 True。

    文件必须在**模块级**包含普通的 ``import sys``；嵌套导入只在所属函数内绑定，
    因此同一文件中模块级的 ``sys.path.append(...)`` 会引发 ``NameError``，根本无法修改路径。
    文件任何位置都不得以其他方式绑定该名称。别名（``import config as sys``）、重新赋值、
    参数、``for`` 目标或 ``case`` 捕获，都会让 ``sys.path.append("scripts")``
    变成无关调用，而它否则会放行有问题的导入。通配符导入也会使文件失去资格，
    因为此处无法读取它绑定了哪些名称。

    有意检查整个文件，而非逐作用域判断。某次调用处哪个绑定生效，涉及作用域与执行顺序，
    本检查不回答这些问题；若文件既导入 ``sys``，又在任何位置重新绑定该名称，
    就不认可它的路径修改，最坏只会产生误报。
    """
    if not any(
        isinstance(node, ast.Import)
        and any(alias.name == "sys" and alias.asname is None for alias in node.names)
        for node in tree.body
    ):
        return False
    for node in ast.walk(tree):
        # 两类节点在绑定字段中带有名称，却不绑定任何内容。
        # `alias` 保存导入名称，由下方的 Import/ImportFrom 分支检查；
        # `keyword` 保存关键字参数名称，因此 `configure(sys=sys)`
        # 传递的是模块，而非重新绑定它。
        if isinstance(node, ast.alias | ast.keyword):
            continue
        if isinstance(node, ast.Import):
            if any(alias.asname == "sys" for alias in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if any(alias.name == "*" for alias in node.names):
                return False
            if any((alias.asname or alias.name) == "sys" for alias in node.names):
                return False
        elif isinstance(node, ast.Name):
            if node.id == "sys" and isinstance(node.ctx, ast.Store | ast.Del):
                return False
        elif _binds_the_name(node, "sys"):
            return False
    return True


class _Value(NamedTuple):
    """本读取器解析出的类 ``sys.path`` 表达式及其运行时类型。

    类型至关重要：``"." / "scripts"`` 会引发 ``TypeError``，
    因此不能在 ``str`` 基值上拼接或沿层级访问。将每个字面量都视为 ``Path``，
    会为运行中的代码永远无法到达的条目授予解析根目录。
    两种类型单独使用都是合法条目，只有在其上继续构建才要求 ``Path``。
    """

    path: Path
    is_path: bool


def _module_level_path_names(
    tree: ast.Module, source: Path, *, calls_readable: bool
) -> dict[str, _Value]:
    """绑定到本读取器可以解析的目录的模块级名称。

    ``sys.path`` 条目通常基于一个名称书写，例如 ``REPO_ROOT / ".github" / "scripts"``，
    因此该名称指向哪里，决定条目是否属于检出目录。读取赋值，才能区分
    ``REPO_ROOT = Path(__file__).resolve().parents[2]`` 与
    ``EXTERNAL_ROOT = Path("/somewhere/else")``。

    若一个名称在文件任何位置被绑定多次，就丢弃它而非猜测：插入路径时哪个绑定生效，
    涉及执行顺序，本检查不回答这类问题。计数涵盖每种绑定形式，
    而非仅包含本读取器碰巧理解的赋值；只统计可读赋值，曾使不可读的首次赋值未被记录，
    进而让可读的第二次赋值看起来像唯一绑定，并将其目录用于一次实际依据首次绑定执行的插入。

    ``calls_readable`` 表示 ``Path`` 和 ``str`` 是否具有其名称通常表示的含义
    （:func:`_path_builtins_are_readable`）。它会排除基于两者构造的赋值，而非整个映射，
    因为读取 ``SCRIPTS = "scripts"`` 不需要这两个名称。
    """
    counts = _binding_counts(tree)
    bindings: dict[str, _Value] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or counts[target.id] != 1:
            continue
        resolved = _static_value(node.value, source, bindings, calls_readable=calls_readable)
        if resolved is not None:
            bindings[target.id] = resolved
    return bindings


def _path_builtins_are_readable(tree: ast.Module) -> bool:
    """若此文件中的 ``Path`` 和 ``str`` 确实具有其名称通常表示的含义，则返回 True。

    名称本身并非保证：本地、导入或重新绑定的同名对象，可能在运行时指向检出目录之外，
    而表达式看起来仍像仓库内路径。因此，只有文件无别名导入前者、且没有重新绑定任一名称时，
    才将两者分别视为 ``pathlib.Path`` 和内置函数。通配符导入的绑定无法在此读取，
    因而与 :func:`_sys_is_the_module` 中一样，会使文件失去资格。

    此条件约束读取器求值的每个 ``Path(...)`` 和 ``str(...)``，而非仅约束经模块级名称访问的表达式。
    若只约束名称映射，即使文件中的 ``Path`` 指向其他对象，
    ``sys.path.insert(0, Path(__file__).parent / "scripts")`` 仍会被信任。
    """
    counts = _binding_counts(tree)
    return not (
        counts["str"] or counts["Path"] > 1 or counts["*"] or not _imports_pathlib_path(tree)
    )


def _imports_pathlib_path(tree: ast.Module) -> bool:
    """文件在模块级执行普通的 ``from pathlib import Path`` 时，返回 True。

    要求模块级导入的原因，与 :func:`_sys_is_the_module` 对 ``import sys`` 的要求相同：
    函数内导入只在该函数作用域中绑定，因此同一文件中模块级的 ``Path(__file__)``
    会引发 ``NameError``，基于它的 ``sys.path`` 修改也不会发生。
    将这样的文件视为可信，等于依据一个从未存在的路径条目放行导入。

    嵌套在模块级 ``try`` 或 ``if`` 中的符合形式的导入确实会产生绑定，
    但仍予以拒绝，而不判断哪个分支会执行。这会少认可一个解析根目录，
    并表现为指出具体位置的失败；本仓库没有文件采用此写法。
    """
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == "pathlib"
        and node.level == 0
        and any(alias.name == "Path" and alias.asname is None for alias in node.names)
        for node in tree.body
    )


def _binding_counts(tree: ast.Module) -> Counter[str]:
    """每个名称在文件所有位置被绑定的次数。

    覆盖整个文件及每种形式，原因与 :func:`_sys_is_the_module` 相同：
    某个表达式处哪个绑定生效，涉及作用域与执行顺序，本检查不回答此问题，
    因此绑定两次的名称直接不读取。保守计数会少认可一个解析根目录，
    并表现为指出具体位置的失败；少计则会静默放行导入。
    """
    counts: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            for alias in node.names:
                counts[alias.asname or alias.name.split(".")[0]] += 1
        elif isinstance(node, ast.alias | ast.keyword):
            continue
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store | ast.Del):
                counts[node.id] += 1
        else:
            for field in _BINDING_FIELDS:
                bound = getattr(node, field, None)
                if isinstance(bound, str):
                    counts[bound] += 1
    return counts


def _static_path(
    node: ast.AST, source: Path, names: dict[str, _Value], *, calls_readable: bool
) -> Path | None:
    """``sys.path`` 条目指定的目录；无法读取时返回 ``None``。

    ``str`` 和 ``Path`` 都是合法条目，因此两种类型都可在此返回结果；
    表达式构建过程中，由 :func:`_static_value` 保持两者的区别。
    """
    value = _static_value(node, source, names, calls_readable=calls_readable)
    return None if value is None else value.path


def _static_value(
    node: ast.AST, source: Path, names: dict[str, _Value], *, calls_readable: bool
) -> _Value | None:
    """路径表达式的值；无法读取时返回 ``None``。

    只理解这些文件实际使用的表达方式：``Path(...)``、``str(...)``、``.resolve()``、
    ``.parent``、``.parents[n]``、对字面量使用 ``/``，以及此前在模块级绑定的名称。
    其他情况都返回 ``None``，条目因此不提供解析根目录；
    检查会报告无法证明合理的导入，而非放行无法检查的导入。

    ``/``、``.parent``、``.parents[n]`` 和 ``.resolve()`` 要求左侧为 ``Path``。
    若左侧是 ``str``，导入时就会引发 ``TypeError`` 或 ``AttributeError``，
    路径修改不会运行，条目也不是解析根目录；这与局部作用域中的 ``Path`` 导入
    不提供解析依据的原因相同，参见 :func:`_imports_pathlib_path`。

    ``calls_readable`` 表示表达式所在文件中的 ``Path`` 和 ``str`` 是否确为
    其名称通常表示的对象（:func:`_path_builtins_are_readable`）。若不是，
    基于任一对象构建的表达式都不可读，也不提供解析依据；
    无论读取器是通过模块级名称读到它，还是它直接写在插入调用中，都如此。
    """
    recurse = partial(_static_value, source=source, names=names, calls_readable=calls_readable)

    def _base(of: ast.AST) -> Path | None:
        """路径运算符的左侧，必须是 ``Path``。"""
        value = recurse(of)
        return value.path if value is not None and value.is_path else None

    if isinstance(node, ast.Constant):
        if isinstance(node.value, str) and node.value:
            return _Value(Path(node.value), is_path=False)
        return None
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        base = _base(node.left)
        if base is None or not isinstance(node.right, ast.Constant):
            return None
        segment = node.right.value
        if not (isinstance(segment, str) and segment):
            return None
        return _Value(base / segment, is_path=True)
    if isinstance(node, ast.Subscript):  # X.parents[n]
        value = node.value
        if not (isinstance(value, ast.Attribute) and value.attr == "parents"):
            return None
        base = _base(value.value)
        index = node.slice
        if base is None or not (isinstance(index, ast.Constant) and isinstance(index.value, int)):
            return None
        parents = base.parents
        return _Value(parents[index.value], is_path=True) if index.value < len(parents) else None
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        base = _base(node.value)
        return _Value(base.parent, is_path=True) if base is not None else None
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "resolve" and not node.args:
            base = _base(func.value)
            return _Value(base, is_path=True) if base is not None else None
        if not (calls_readable and isinstance(func, ast.Name) and len(node.args) == 1):
            return None
        # `__file__` 就是当前文件，仓库内的每个基准路径都由它构建。
        if func.id == "Path":
            arg = node.args[0]
            if isinstance(arg, ast.Name) and arg.id == "__file__":
                return _Value(source, is_path=True)
            inner = recurse(arg)
            return _Value(inner.path, is_path=True) if inner is not None else None
        if func.id == "str":
            inner = recurse(node.args[0])
            return _Value(inner.path, is_path=False) if inner is not None else None
    return None


def explicit_path_inserts(path: Path, root: Path) -> list[Path]:
    """文件自行放入 ``sys.path`` 的目录。

    ``tests/test_notebook_sync.py`` 会在导入 ``notebook_provenance`` 前执行
    ``sys.path.insert(0, REPO_ROOT / ".github" / "scripts")``。
    这是真实的解析根目录，因此检查认可它，而非要求添加允许列表条目。

    只返回仓库内的目录，且在解析两侧路径后判断，使 ``..`` 路径段和符号链接无法越出检出目录。
    绝对路径条目保留自身含义，不会被重新解释为仓库相对路径；
    落在仓库外的路径不可能包含本仓库发布的模块，因此不提供解析依据。

    从表达式读取条目指向，而非根据其中的字面量猜测，见 :func:`_static_path`。
    只取字面量会使 ``EXTERNAL_ROOT / "scripts"`` 与 ``REPO_ROOT / "scripts"`` 无法区分，
    从而依据一个位于仓库中、却不在运行时代码搜索路径上的模块放行导入。
    本读取器无法理解的表达式不返回结果，代价是报告文件和行号的误报，而非静默放行。

    接收调用的对象必须是标准库的 ``sys.path``。若匹配任意 ``x.path.append()``，
    就会让无关调用将有问题的导入变成已解析导入，造成本检查要防止的那类漏报。
    因此同时检查属性名称和名称绑定，见 :func:`_sys_is_the_module`。
    本仓库的每次路径修改都是普通的 ``sys.path.insert``，且所在文件无别名导入 ``sys``。

    不考虑位置和作用域：文件任何位置的路径修改都对其中所有导入有效。
    因此，插入位于导入之后，或位于无人调用的函数内的文件也会被接受。
    静态判断这类情况需要模拟执行顺序，即哪条路径到达哪个导入；
    为捕捉一个在受影响导入执行时就会报错的失败，这样做却会拒绝合法形式，
    例如 ``if condition: sys.path.insert(...); import tool``，
    或在插入之前定义的函数中延迟执行的导入。
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return []
    if not _sys_is_the_module(tree):
        return []
    resolved_root = root.resolve()
    calls_readable = _path_builtins_are_readable(tree)
    names = _module_level_path_names(tree, path, calls_readable=calls_readable)
    roots: list[Path] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (
            isinstance(func, ast.Attribute)
            and func.attr in {"insert", "append"}
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "path"
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "sys"
        ):
            continue
        for arg in node.args:
            inserted = _static_path(arg, path, names, calls_readable=calls_readable)
            if inserted is None:
                continue
            # 绝对路径条目保持绝对形式。将 "/scripts" 改写为 <repo>/scripts，
            # 会声称 Python 搜索了一个实际从未搜索的目录；仓库外的根目录又不可能包含本仓库发布的模块，
            # 因此无论哪种情况，在此都不是解析根目录。包含关系按解析后的路径判断，实际使用的也是解析后路径：
            # `<repo>/../external` 在字面上的祖先目录中包含 `<repo>`，
            # 而仓库内的符号链接也可能指向任何地方。
            inserted = (inserted if inserted.is_absolute() else root / inserted).resolve()
            if inserted == resolved_root or resolved_root in inserted.parents:
                roots.append(inserted)
    return roots


@lru_cache(maxsize=1)
def entry_point_dirs(root: Path) -> frozenset[Path]:
    """Notebook 实际运行所在的目录。

    若目录包含带编号的 Notebook 脚本（``01_x.py``），就符合条件。
    它们是入口，因此只有这些目录会在实际运行时成为 ``sys.path[0]``。
    将*每个*祖先目录都视为可导入，会放行运行时失败的直接同级模块导入。
    """
    dirs: set[Path] = set()
    for path in root.rglob("[0-9][0-9]_*.py"):
        parts = path.relative_to(root).parts
        if any(p in SKIP_DIRS for p in parts):
            continue
        dirs.add(path.parent)
    return frozenset(dirs)


def is_entry_point(source: Path) -> bool:
    """``source`` 是会被直接运行的文件时，返回 True。

    三个信号都表示“Python 运行此文件，因此它所在目录就是 ``sys.path[0]``”：
    带编号的 Notebook 脚本（``01_x.py``）、测试模块，或 ``__main__`` 保护条件。
    """
    name = source.name
    if (len(name) > 3 and name[:2].isdigit() and name[2] == "_") or name.startswith("test_"):
        return True
    if name == "conftest.py":
        return True
    try:
        return "__main__" in source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False


def _resolution_roots(source: Path, root: Path) -> list[Path]:
    """导入 ``source`` 时位于 ``sys.path`` 上的目录。

    若发起导入的文件就是被运行的脚本，它自身的目录就是 ``sys.path[0]``；
    仓库根目录是项目文档规定的 Notebook 运行工作目录；
    只有包含 Notebook、因而可以作为入口的祖先目录才计入
    （``16_strategy_simulation/validation/adapters/`` 就是这样导入 ``validation`` 的）；
    再加上文件自行插入的路径。
    """
    entries = entry_point_dirs(root)
    bases: list[Path] = [root]
    # 只有文件本身被直接运行时，其所在目录才是 sys.path[0]。
    # 对仅被导入的模块，它的目录不在搜索路径中，因此无条件认可该目录，
    # 会放行运行时失败的直接同级模块导入。
    if source.parent in entries or is_entry_point(source):
        bases.append(source.parent)
    parent = source.parent
    while parent != root and root in parent.parents:
        parent = parent.parent
        if parent in entries:
            bases.append(parent)
    bases.extend(explicit_path_inserts(source, root))
    return bases


def _resolves_under(package: Path, parts: list[str]) -> bool:
    """``parts`` 指定 ``package`` 下的模块或包时，返回 True。"""
    for component in parts[:-1]:
        package = package / component
        if not package.is_dir():
            return False
    leaf = parts[-1]
    return (package / f"{leaf}.py").is_file() or (package / leaf).is_dir()


def resolves_relative(name: str, level: int, source: Path, root: Path) -> bool:
    """相对导入能解析到磁盘上的模块时，返回 True。

    以发起导入的文件所属包为基准，向上移动 ``level - 1`` 次。
    两种形式都要求模块存在：``from .mod import x`` 需要 ``mod.py``，
    ``from . import x`` 需要 ``x.py``。第二种形式曾使第 21 章那类缺陷复发，
    要求文件存在才能封住这一问题；本规则会拒绝哪种合法形式，以及为何接受这一取舍，见模块文档字符串。
    """
    anchor = source.parent
    for _ in range(level - 1):
        anchor = anchor.parent
        if root not in anchor.parents and anchor != root:
            return False
    return _resolves_under(anchor, name.split("."))


def resolves_in_repo(name: str, source: Path, root: Path) -> bool:
    """点分模块名称 ``name`` 能解析到仓库文件时，返回 True。

    点分路径的每个组成部分都必须存在：即使 ``utils`` 是真实包，
    ``from utils.missing import x`` 也会在导入时失败，因此在此也必须失败。

    中间组成部分只需是目录。本仓库大多数包是 PEP 420 命名空间包：
    ``data/equities/`` 没有 ``__init__.py``，但 ``data.equities.loader`` 可以正确导入。
    因此，要求 ``__init__.py`` 会拒绝 53 个实际可用的导入。
    """
    parts = name.split(".")
    return any(_resolves_under(base, parts) for base in _resolution_roots(source, root))


def iter_source_files(root: Path):
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).parts
        # SKIP_DIRS 整体排除 ``.github``，对工作流 YAML 来说这是正确的，
        # 但对 ``.github/scripts/`` 不对：该目录包含仓库自身的检查脚本和 Notebook 工具。
        # 其中有问题的导入与其他位置属于同类缺陷，本文件也位于其中，
        # 因此将此子目录重新纳入扫描。
        if parts[:2] == (".github", "scripts"):
            parts = parts[2:]
        if any(p in SKIP_DIRS for p in parts):
            continue
        yield path


def main() -> int:
    root = REPO_ROOT
    allowed = third_party_names(root)
    failures: list[tuple[Path, int, str]] = []

    for path in iter_source_files(root):
        for name, lineno, level in imports_with_lines(path):
            if level > 0:
                if not resolves_relative(name, level, path, root):
                    failures.append((path.relative_to(root), lineno, "." * level + name))
                continue
            # 第三方包与标准库按顶层名称分类：不导入已安装分发包，就无法检查它的子模块，
            # 而本检查有意不执行导入。名称精确匹配：导入区分大小写，
            # 因此无论分发包名称采用何种大小写，`import NumPy` 都会在运行时失败。
            top = name.split(".")[0]
            if top in STDLIB or top in allowed:
                continue
            if resolves_in_repo(name, path, root):
                continue
            failures.append((path.relative_to(root), lineno, name))

    if failures:
        print(f"{len(failures)} unresolvable import(s):\n", file=sys.stderr)
        for rel, lineno, name in failures:
            print(f"  {rel}:{lineno}: cannot resolve {name!r}", file=sys.stderr)
        print(
            "\nEach import above is neither stdlib, nor a file in this repo, nor a\n"
            "declared dependency. Either add the missing module, declare the\n"
            "package in pyproject.toml, or (if its import name differs from its\n"
            "distribution name) add it to IMPORT_ALIASES in this script.",
            file=sys.stderr,
        )
        return 1

    print(f"OK: every import in {sum(1 for _ in iter_source_files(root))} files resolves.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
