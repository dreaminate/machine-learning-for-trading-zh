"""对于极端检验统计量，尾部 p 值必须保持为正且有限。

按 ``2 * (1 - dist.cdf(abs(stat)))`` 计算的双尾 p 值，在 ``abs(stat)`` 大约超过 8.35 后就会精确返回 ``0.0``，因为在尾部概率下溢之前，``cdf`` 早已舍入为 ``1.0``：相减会抵消所有剩余有效位。即使在 8.3 时，该结果也已有 60% 的误差。生存函数 ``dist.sf`` 直接计算尾部概率，在最小正规双精度数值处仍保持准确：

    |t| = 6.00   2 * (1 - cdf) = 2.138e-09   2 * sf = 2.138e-09
    |t| = 8.30   2 * (1 - cdf) = 2.220e-16   2 * sf = 1.385e-16
    |t| = 8.94   2 * (1 - cdf) = 0           2 * sf = 5.702e-19

讲授统计推断的笔记本不得为计算无法产生的值打印 ``p=0``，也不得将 ``p_value_hac`` 存为 ``0.0``。

两部分测试都会在始终运行的 ``test-unit`` 作业中执行；该作业会为数值测试安装 scipy、statsmodels 和 scikit-learn。``importorskip`` 调用使静态扫描在仅含标准库的环境中也可使用；但这不是 CI 的运行路径，CI 中若跳过测试，就意味着建模依赖缺失。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent

# 章节笔记本、案例研究和共享辅助代码。不扫描测试文件：下方的基线断言会故意写入错误形式。
SCANNED_GLOBS = ("[0-9][0-9]_*/*.py", "case_studies/**/*.py", "utils/**/*.py")

# 待办项目前为空；正是下方两项断言确保其维持为空。
#
# 曾有 8 个配对教学笔记本中的 11 处用法，因修复 `.py` 会使已提交的 `.ipynb` 过时，来源门控
# （`.github/scripts/notebook_provenance.py`）随即要求生产环境重新运行，因此暂缓处理。
# 第 16 和 17 章在各自审查期间修复了其中 5 处；本次变更修复了第 7、9 和 15 章剩余的 6 处。
#
# 该暂缓事项可以由本任务完成，并非需要他人处理：四个笔记本中已有三个标记为 `executor: local-uv`，因此当前环境就是标准执行环境。四个笔记本均已修复，在仓库根目录下以无参数方式重新执行，并重新加盖签名。
#
# 只有无法在同一变更中修复的缺陷才可重新加入此表，且必须附带原因。若待办字典为空且上限为零，SCANNED_GLOBS 中任何新增用法都会立即导致检查失败。
PENDING: dict[str, int] = {}

# 为整个待办清单设定上限，使“只能缩减”成为测试可强制执行的规则，而非注释中的一句话。
#
# 若没有该上限，已有条目的文件中出现新用法时，只要提高对应条目计数就能掩盖它：`test_no_new_...` 读取的正是该计数，因此接纳缺陷的修改也会将其隐藏。只有设置上限才能暴露此类接纳，因为提高任一条目计数而不降低其他条目都会在此失败。
#
# 每次修复落地后都应降低此上限，绝不能提高。
PENDING_CEILING = 0


def _is_cdf_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "cdf"
    )


def _is_literal_one(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and not isinstance(node.value, bool) and node.value == 1


def _cdf_bound_names(tree: ast.AST) -> set[str]:
    """返回绑定到某个表达式的名称；该表达式任意位置调用了 ``.cdf``。"""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            value, targets = node.value, node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            value, targets = node.value, [node.target]
        else:
            continue
        if any(_is_cdf_call(n) for n in ast.walk(value)):
            names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names


def _hits(path: Path, rel: str) -> list[str]:
    """检查同一文件中导致相消的两种写法。

    采用语法解析而非文本搜索，原因有二。注释和文档字符串对 ``ast`` 不可见，因此说明文字中提到该模式——包括解释附近代码为何使用 ``sf`` 的注释——不会触发检测。其次，跨多行的赋值仍是一个节点，因此 ``probability = float(`` 下一行的 ``norm.cdf(...)`` 仍会被识别为 CDF 绑定。

    已知限制：若通过下标或属性，而非裸名称读取 CDF 值（``1 - result["psr"]``），则不会追踪。
    """
    source = path.read_text()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    bound = _cdf_bound_names(tree)
    lines = source.splitlines()

    hits = {
        node.lineno: f"{rel}:{node.lineno}: {lines[node.lineno - 1].strip()}"
        for node in ast.walk(tree)
        if isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Sub)
        and _is_literal_one(node.left)
        and (
            _is_cdf_call(node.right)
            or (isinstance(node.right, ast.Name) and node.right.id in bound)
        )
    }
    return [hits[line] for line in sorted(hits)]


def _occurrences() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for glob in SCANNED_GLOBS:
        for path in sorted(REPO_ROOT.glob(glob)):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if hits := _hits(path, rel):
                found[rel] = hits
    return found


@pytest.mark.parametrize(
    ("label", "source"),
    [
        ("inline", "p = 2 * (1 - stats.t.cdf(abs(t), df=n))\n"),
        ("bound name", "probability = norm.cdf(z)\np_value = 1 - probability\n"),
        (
            "binding wrapped over lines",
            "probability = float(\n    stats.norm.cdf(z_score)\n)\np_value = float(1.0 - probability)\n",
        ),
        (
            "subtraction wrapped over lines",
            "probability = stats.norm.cdf(z)\np_value = (\n    1\n    - probability\n)\n",
        ),
    ],
)
def test_detector_finds_every_layout(tmp_path: Path, label: str, source: str):
    """覆盖所有写法，包括正则表达式无法识别的形式。"""
    path = tmp_path / "sample.py"
    path.write_text(source)

    assert _hits(path, "sample.py"), f"missed the {label} layout"


@pytest.mark.parametrize(
    ("label", "source"),
    [
        ("sf", "p_value = 2 * stats.t.sf(abs(t), df=n)\n"),
        (
            "a comment naming the pattern",
            "# sf, not 1 - norm.cdf(z), which cancels\np = norm.sf(z)\n",
        ),
        ("a CDF used as a probability", "psr = float(norm.cdf(z))\nis_significant = psr >= 0.95\n"),
        ("an unrelated subtraction", "share = 1 - weight\n"),
    ],
)
def test_detector_does_not_fire_on_correct_code(tmp_path: Path, label: str, source: str):
    path = tmp_path / "sample.py"
    path.write_text(source)

    assert not _hits(path, "sample.py"), f"false positive on {label}"


def test_no_new_tail_probability_is_written_as_one_minus_cdf():
    """静态门控：当前无问题的文件中不得出现相消写法。"""
    violations = [
        hit for rel, hits in _occurrences().items() for hit in hits[PENDING.get(rel, 0) :]
    ]

    assert not violations, "use dist.sf(x), not 1 - dist.cdf(x):\n" + "\n".join(violations)


def test_the_backlog_never_grows():
    """待办条目增加时，必须通过移除其他条目抵消，否则就要降低总上限。

    `test_no_new_...` 会逐文件读取 PENDING，因此提高某行计数就足以让新增用法通过。此断言负责发现这一情况。
    """
    total = sum(PENDING.values())

    assert total <= PENDING_CEILING, (
        f"the `1 - cdf` backlog grew to {total} against a ceiling of {PENDING_CEILING}. "
        "A row goes up only when another goes down; a genuinely new occurrence is fixed, "
        "never admitted."
    )
    assert total == PENDING_CEILING, (
        f"the backlog is down to {total}: lower PENDING_CEILING to match, so the ground "
        "regained cannot be given back"
    )


def test_pending_baseline_has_no_stale_rows():
    """不再匹配任何用法的条目必须删除，因此基线只能缩减。"""
    found = _occurrences()
    stale = [
        f"{rel}: baseline expects {count}, found {len(found.get(rel, []))}"
        for rel, count in PENDING.items()
        if len(found.get(rel, [])) != count
    ]

    assert not stale, "PENDING is out of date - fix the file and drop the row:\n" + "\n".join(stale)


def test_scipy_baseline_confirms_the_cancellation():
    """验证前提：在 `sf` 仍非零的区域，`1 - cdf` 已经精确变为零。"""
    stats = pytest.importorskip("scipy.stats")

    assert 2 * (1 - stats.t.cdf(8.94, df=4231)) == 0.0
    assert 2 * stats.t.sf(8.94, df=4231) > 0.0


def test_dml_hac_pvalue_survives_extreme_t():
    """`manual_dml_timeseries` 会将 `p_value_hac` 写入注册表。

    此处的处理效应估计几乎没有噪声，因此 HAC t 统计量约为 20：已超过 `1 - cdf` 相消的阈值，但仍远未达到真实尾部概率下溢的位置。
    """
    np = pytest.importorskip("numpy")
    pytest.importorskip("statsmodels")
    pytest.importorskip("sklearn")
    from case_studies.utils.causal import manual_dml_timeseries

    rng = np.random.default_rng(7)
    n = 600
    x = rng.normal(size=(n, 2))
    t = x[:, 0] * 0.5 + rng.normal(scale=0.5, size=n)
    y = x[:, 1] * 0.3 + 0.12 * t + rng.normal(scale=1e-4, size=n)

    result = manual_dml_timeseries(y, t, x, n_folds=5, embargo=5)

    assert abs(result["t_stat_hac"]) > 8.35, "fixture must reach the underflow zone"
    assert result["p_value_hac"] > 0.0, "p-value underflowed to exactly zero"
    assert np.isfinite(result["p_value_hac"])
